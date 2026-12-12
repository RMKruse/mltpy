"""Acceptance measurement for #219: the byte-bounded Bernstein cache.

Runs against whichever ``mltpy`` is first on ``PYTHONPATH`` (the parent commit
extracted with ``git archive``, or the branch), one workload per process, and
writes one JSON per (revision, workload). ``summarize.py`` compares them.

    python harness.py fit     --workload boxcox_exact_1e4 --reps 5 --out f.json
    python harness.py predict --out p.json
    python harness.py list

Fit mode: one warm-up run (discarded), then ``reps`` timed runs. Each run
clears the global cache first (cold, as in #289), times ``fit`` (and
``confint(type="profile")`` on the profile workloads), fingerprints theta, the
log-likelihood and the CI bounds as float hex, and records the global cache
payload left behind. Payload = content-key bytes + array bytes, arrays
deduplicated by base buffer (the parent's raw ``B`` is its assembled ``B``).

Workloads are the 23 of ``research/basis-cache-fitting`` (same data, seeds and
configs; copied here because that harness imports the parent's raw-cache
constant) plus ``mlt_exact_o20_3e5``, whose assembled set is 98.4 MiB, above
the 64 MiB budget.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import scipy

import mltpy
import mltpy.basis as mb
from mltpy import (
    MLT,
    BernsteinBasis,
    BoxCox,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel,
    Coxph,
    InteractionBasis,
    OptimizerConfig,
    Survreg,
)

SEED = 0
MIB = 2.0**20


def cfg() -> OptimizerConfig:
    return OptimizerConfig(random_state=SEED)


# ---------------------------------------------------------------------------
# Cache access that works on both revisions
# ---------------------------------------------------------------------------


def _base(a: np.ndarray) -> np.ndarray:
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


def payload() -> int:
    """Retained global payload: key bytes + deduplicated array bytes."""
    total = 0
    arrays: list[np.ndarray] = []
    raw = getattr(mb, "_bernstein_cache", None)
    if raw is not None:  # parent only
        for key, arr in list(raw.items()):
            total += len(key[1])
            arrays.append(arr)
    for key, (B, dB) in list(mb._bernstein_assembled_cache.items()):
        total += len(key[2])
        arrays += [B, dB]
    seen: set[int] = set()
    for arr in arrays:
        b = _base(arr)
        if id(b) not in seen:
            seen.add(id(b))
            total += b.nbytes
    return total


def clear() -> None:
    if hasattr(mb, "_clear_bernstein_assembled_cache"):
        mb._clear_bernstein_assembled_cache()
    else:
        mb._bernstein_cache.clear()
        mb._bernstein_assembled_cache.clear()


# ---------------------------------------------------------------------------
# Workloads (copied from research/basis-cache-fitting/harness.py)
# ---------------------------------------------------------------------------


def _shift_data(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rx = np.random.default_rng(7)
    X = rx.uniform(-1, 1, (n, 3))
    r = np.random.default_rng(11 + n)
    y = np.clip(
        np.exp(0.5 * r.normal(size=n) + 0.7 + X @ [0.3, -0.2, 0.1]), 0.05, 9.95
    )
    cens = r.uniform(size=n) < 0.3
    return y, X, cens


@dataclass
class Workload:
    name: str
    path: str
    n: int
    fit: Callable[[], Any]
    confint: bool = False


def _q(f: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def _tag(n: int) -> str:
    return f"{n:.0e}".replace("+0", "").replace("+", "")


def workloads() -> dict[str, Workload]:  # noqa: C901 - a flat list of cells
    W: dict[str, Workload] = {}

    def add(w: Workload) -> None:
        W[w.name] = w

    for n in (1_000, 10_000, 100_000):
        tag = _tag(n)
        y, X, cens = _shift_data(n)
        rc = CensoredData.right_censored(y, cens)

        add(Workload(
            f"boxcox_exact_{tag}", "exact shift, BoxCox x3, order 6", n,
            lambda y=y, X=X: BoxCox(support=(0.0, 10.0), order=6,
                                    optimizer_config=cfg()).fit(y, X=X)))
        add(Workload(
            f"coxph_right_{tag}", "right-censored 30%, Coxph x3, order 6", n,
            lambda rc=rc, X=X: Coxph(support=(0.0, 10.0), order=6,
                                     optimizer_config=cfg()).fit(rc, X=X)))
        add(Workload(
            f"survreg_right_{tag}", "right-censored Survreg weibull (log y)", n,
            lambda rc=rc, X=X: Survreg(support=(0.04, 10.5), distribution="weibull",
                                       order=6, optimizer_config=cfg()).fit(rc, X=X)))
        add(Workload(
            f"mlt_exact_o20_{tag}", "exact, MLT order 20, no X", n,
            lambda y=y: MLT(order=20, support=(0.0, 10.0),
                            optimizer_config=cfg()).fit(y)))

        lo = np.where(cens, 0.8 * y, y)
        hi = np.where(cens, np.minimum(1.25 * y, 9.99), y)
        ex = np.where(cens, np.nan, y)
        ic = CensoredData(exact=ex, lower=lo, upper=hi)
        add(Workload(
            f"mlt_interval_{tag}", "70% exact + 30% interval, BoxCox x3", n,
            lambda ic=ic, X=X: BoxCox(support=(0.0, 10.0), order=6,
                                      censoring=CensoringType.INTERVAL,
                                      optimizer_config=cfg()).fit(ic, X=X)))

        lc = CensoredData.left_censored(y, cens)
        add(Workload(
            f"mlt_left_{tag}", "left-censored 30%, MLT, order 6", n,
            lambda lc=lc: MLT(order=6, support=(0.0, 10.0),
                              censoring=CensoringType.LEFT,
                              optimizer_config=cfg()).fit(lc)))

        tl = y * np.random.default_rng(5).uniform(0.0, 0.5, n)
        tr = CensoredData.left_truncated(y, tl, censored=cens)
        add(Workload(
            f"coxph_trunc_{tag}", "left-truncated + right-censored, Coxph x3 (K=5)",
            n,
            lambda tr=tr, X=X: Coxph(support=(0.0, 10.0), order=6,
                                     optimizer_config=cfg()).fit(tr, X=X)))

        w = np.random.default_rng(9).uniform(0.5, 2.0, n)
        off = np.random.default_rng(10).normal(0.0, 0.2, n)
        add(Workload(
            f"boxcox_wo_{tag}", "exact, BoxCox x3, weights + offset", n,
            lambda y=y, X=X, w=w, off=off: BoxCox(
                support=(0.0, 10.0), order=6, optimizer_config=cfg()
            ).fit(y, X=X, weights=w, offset=off)))

        Xs = np.random.default_rng(22).uniform(-1, 1, (n, 1))
        add(Workload(
            f"boxcox_scaled_{tag}", "exact, BoxCox x1 + scaling x1", n,
            lambda y=y, X=X, Xs=Xs: BoxCox(
                support=(0.0, 10.0), order=6, optimizer_config=cfg(), scaling=Xs
            ).fit(y, X=X[:, :1])))

        r = np.random.default_rng(20261031)
        Xi = r.uniform(-1, 1, (n, 1))
        yi = np.clip(r.normal(0.4 * Xi[:, 0], 1), -3.9, 3.9)

        def ia(yi: np.ndarray = yi, Xi: np.ndarray = Xi) -> Any:
            ib = InteractionBasis(
                y_basis=BernsteinBasis(order=4, support=(-4.0, 4.0)),
                x_basis=BernsteinBasis(order=2, support=(-1.0, 1.0)))
            return ConditionalTransformationModel(
                basis=ib, base_distribution="normal",
                optimizer_config=cfg()).fit(yi, Xi)

        add(Workload(f"ia_bs4x2_{tag}", "interaction Bs4 x Bs2, exact", n, ia))

    for base in ("boxcox_exact_1e3", "coxph_right_1e3"):
        b = W[base]
        add(Workload(f"profile_{base}", f"profile confint on {base}", b.n, b.fit,
                     confint=True))

    # New for #219: a training design above the 64 MiB budget (98.4 MiB).
    n = 300_000
    y, _, _ = _shift_data(n)
    add(Workload(
        "mlt_exact_o20_3e5", "exact, MLT order 20, no X (design 98.4 MiB)", n,
        lambda y=y: MLT(order=20, support=(0.0, 10.0),
                        optimizer_config=cfg()).fit(y)))
    return W


CELLS = [
    "boxcox_exact_1e3", "boxcox_exact_1e4", "boxcox_exact_1e5",
    "mlt_exact_o20_1e4", "mlt_exact_o20_1e5", "mlt_exact_o20_3e5",
    "coxph_right_1e3", "coxph_right_1e4", "coxph_right_1e5",
    "survreg_right_1e3", "survreg_right_1e4", "survreg_right_1e5",
    "mlt_interval_1e3", "mlt_interval_1e4", "mlt_interval_1e5",
    "mlt_left_1e3", "mlt_left_1e4",
    "coxph_trunc_1e3",
    "boxcox_wo_1e4", "boxcox_scaled_1e4",
    "ia_bs4x2_1e3", "ia_bs4x2_1e4",
    "profile_boxcox_exact_1e3", "profile_coxph_right_1e3",
]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def env() -> dict[str, Any]:
    return {
        "mltpy_file": mltpy.__file__,
        "has_raw_cache": hasattr(mb, "_bernstein_cache"),
        "budget_bytes": getattr(mb, "_BERNSTEIN_ASSEMBLED_CACHE_MAXBYTES", None),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": psutil.cpu_count(),
        "mem_total_gib": psutil.virtual_memory().total / 2**30,
        "load_avg": list(psutil.getloadavg()),
    }


def one_run(w: Workload) -> dict[str, Any]:
    clear()
    gc.collect()
    t0 = time.perf_counter()
    model = _q(w.fit)
    out: dict[str, Any] = {
        "t_fit": time.perf_counter() - t0,
        "payload_after_fit": payload(),
        "theta_hex": np.asarray(model.theta_, dtype=float).tobytes().hex(),
        "loglik_hex": float(model.result_.log_likelihood).hex(),
        "converged": bool(model.result_.converged),
        "load_avg": list(psutil.getloadavg()),
    }
    if w.confint:
        t0 = time.perf_counter()
        ci = _q(lambda: model.confint(type="profile"))
        out["t_confint"] = time.perf_counter() - t0
        out["ci_hex"] = np.asarray(ci, dtype=float).tobytes().hex()
        out["payload_after_confint"] = payload()
    return out


def run_fit(name: str, reps: int) -> dict[str, Any]:
    w = workloads()[name]
    warm = one_run(w)
    runs = [one_run(w) for _ in range(reps)]
    t = [r["t_fit"] + r.get("t_confint", 0.0) for r in runs]
    fingerprints = {
        (r["theta_hex"], r["loglik_hex"], r.get("ci_hex")) for r in [warm, *runs]
    }
    return {
        "mode": "fit", "workload": name, "path": w.path, "n": w.n, "reps": reps,
        "env": env(), "warm": warm, "runs": runs,
        "median_s": statistics.median(t), "min_s": min(t), "max_s": max(t),
        "deterministic": len(fingerprints) == 1,
    }


def run_predict() -> dict[str, Any]:
    """32 changing 10^5-row `density` batches at orders 6 and 20, then a
    repeated 550k-row grid at order 6 (largest group under 64 MiB: 559k)."""
    rng = np.random.default_rng(219)
    out: dict[str, Any] = {"mode": "predict", "env": env(), "batches": {}}
    for order in (6, 20):
        model = _q(lambda o=order: MLT(order=o, support=(0.0, 10.0),
                                       optimizer_config=cfg()).fit(
            rng.uniform(0.5, 9.5, 500)))
        clear()
        gc.collect()
        n = 100_000
        for i in range(32):
            model.predict(np.linspace(0.0, 10.0 - 1e-3 * i, n), what="density")
        out["batches"][str(order)] = {
            "n": n, "calls": 32, "payload_bytes": payload(),
            "payload_mib": payload() / MIB,
            "entries": len(mb._bernstein_assembled_cache),
        }
    model = _q(lambda: MLT(order=6, support=(0.0, 10.0),
                           optimizer_config=cfg()).fit(rng.uniform(0.5, 9.5, 500)))
    clear()
    grid = np.linspace(0.0, 10.0, 550_000)
    timings = []
    for _ in range(4):
        t0 = time.perf_counter()
        model.predict(grid, what="density")
        timings.append(time.perf_counter() - t0)
    key = (model.basis.order, model.basis.support, grid.tobytes())
    out["repeated_grid"] = {
        "n": len(grid), "resident": key in mb._bernstein_assembled_cache,
        "first_s": timings[0], "repeat_median_s": statistics.median(timings[1:]),
        "payload_mib": payload() / MIB,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "predict", "list"])
    ap.add_argument("--workload")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.mode == "list":
        sys.stdout.write("\n".join(CELLS) + "\n")
        return
    res = run_fit(a.workload, a.reps) if a.mode == "fit" else run_predict()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
