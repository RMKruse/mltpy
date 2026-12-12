"""Before/after benchmark for #220 (censored row groups prepared once per fit).

One process per (source tree, workload, mode); ``run_all.sh`` sets the
thread variables and ``PYTHONPATH``. Modes:

* ``time``: one discarded warm-up fit, then ``REPS`` timed fits; the median
  and every rep are recorded.
* ``profile``: one fit under :mod:`cProfile`; calls and cumulative time of the
  mask/slice helpers, the Bernstein evaluations and the total.
* ``memory``: one fit under :mod:`tracemalloc` (after a warm-up fit, so
  imports and SciPy's lazy state are not counted); the traced peak.

Usage: ``python bench.py <mode> <workload> <out.json> <label>``;
``python bench.py list`` prints the workloads.
"""

from __future__ import annotations

import cProfile
import json
import os
import platform
import pstats
import statistics
import subprocess
import sys
import time
import tracemalloc
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy

from mltpy.tram import BoxCox, Coxph
from mltpy.variables import CensoredData, CensoringType

REPS = 7


def _coxph_right_5000() -> Callable[[], Any]:
    """The issue's case: 5,000 rows, 3 covariates, right-censored Coxph."""
    rng = np.random.default_rng(20)
    n = 5000
    X = rng.normal(size=(n, 3))
    t = rng.weibull(1.5, n) * np.exp(-0.4 * X[:, 0] + 0.3 * X[:, 1]) + 0.01
    c = rng.exponential(2.0, n)
    y = CensoredData.right_censored(np.minimum(t, c), t > c)
    support = (0.0, float(np.minimum(t, c).max()) * 1.05)
    return lambda: Coxph(support=support).fit(y, X)


def _boxcox_interval_5000() -> Callable[[], Any]:
    """BoxCox on 5,000 rows: 40% exact, 40% interval, 10% left-, 10% right-open."""
    rng = np.random.default_rng(21)
    n = 5000
    X = rng.normal(size=(n, 3))
    y = np.exp(0.5 * X[:, 0] - 0.3 * X[:, 2] + rng.normal(scale=0.4, size=n))
    kind = rng.choice(4, size=n, p=[0.4, 0.4, 0.1, 0.1])
    exact = np.where(kind == 0, y, np.nan)
    lower = np.where(kind == 2, -np.inf, np.where(kind == 1, 0.8 * y, y))
    upper = np.where(kind == 3, np.inf, np.where(kind == 1, 1.25 * y, y))
    cd = CensoredData(exact=exact, lower=lower, upper=upper)
    support = (0.0, float(upper[np.isfinite(upper)].max()) * 1.05)
    return lambda: BoxCox(support=support, censoring=CensoringType.INTERVAL).fit(cd, X)


def _coxph_truncated_2000() -> Callable[[], Any]:
    """Left-truncated, right-censored Coxph on 2,000 rows (K = 5 search)."""
    rng = np.random.default_rng(22)
    n = 2000
    X = rng.normal(size=(n, 3))
    t = rng.weibull(1.5, n) * np.exp(-0.4 * X[:, 0] + 0.3 * X[:, 1]) + 0.05
    entry = t * rng.uniform(0.0, 0.6, n)
    entry[rng.uniform(size=n) < 0.3] = 0.0
    y = CensoredData.left_truncated(t, entry, rng.uniform(size=n) < 0.25)
    support = (0.0, float(t.max()) * 1.05)
    return lambda: Coxph(support=support).fit(y, X)


WORKLOADS: dict[str, Callable[[], Callable[[], Any]]] = {
    "coxph_right_5000": _coxph_right_5000,
    "boxcox_interval_5000": _boxcox_interval_5000,
    "coxph_truncated_2000": _coxph_truncated_2000,
}

FUNCS = (
    "_slice_optional",
    "_weighted_mask",
    "_build_truncation_context",
    "build",  # _CensoredDesign.build / _TruncRows.build (after only)
    "evaluate_with_derivative",
    "evaluate",
    "_negative_log_likelihood_from_dist",
    "_hessian_from_dist",
)


def _meta(label: str, workload: str, mode: str) -> dict[str, Any]:
    import mltpy

    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "label": label,
        "workload": workload,
        "mode": mode,
        "mltpy": mltpy.__file__,
        "revision": revision,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "loadavg": os.getloadavg(),
    }


def _likelihood_function(stats: pstats.Stats, name: str) -> dict[str, float]:
    calls = 0
    cum = 0.0
    for (path, _line, func), row in stats.stats.items():  # type: ignore[attr-defined]
        if func != name:
            continue
        if name in ("build", "evaluate", "evaluate_with_derivative") and not (
            path.endswith("likelihood.py") or path.endswith("basis.py")
        ):
            continue
        calls += row[1]
        cum += row[3]
    return {"calls": calls, "cumtime_s": cum}


def main(argv: list[str]) -> None:
    if argv[1] == "list":
        print("\n".join(WORKLOADS))
        return
    mode, workload, out, label = argv[1:5]
    warnings.simplefilter("ignore")
    fit = WORKLOADS[workload]()
    record = _meta(label, workload, mode)
    fit()  # warm-up: imports, SciPy and NumPy lazy state
    if mode == "time":
        reps = []
        for _ in range(REPS):
            start = time.perf_counter()
            fit()
            reps.append(time.perf_counter() - start)
        record["reps_s"] = reps
        record["median_s"] = statistics.median(reps)
    elif mode == "profile":
        profiler = cProfile.Profile()
        start = time.perf_counter()
        profiler.enable()
        fit()
        profiler.disable()
        record["profiled_wall_s"] = time.perf_counter() - start
        stats = pstats.Stats(profiler)
        record["total_tt_s"] = stats.total_tt  # type: ignore[attr-defined]
        record["functions"] = {
            name: _likelihood_function(stats, name) for name in FUNCS
        }
    elif mode == "memory":
        tracemalloc.start()
        fit()
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        record["peak_traced_bytes"] = peak
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    with open(out, "w") as fh:
        json.dump(record, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv)
