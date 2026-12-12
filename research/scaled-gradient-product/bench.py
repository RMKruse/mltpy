"""Time and trace the scaled exact-data gradient kernels (#221).

Usage: PYTHONPATH=<src> python bench.py LABEL OUT.json

Calls the real kernels, ``_ll_and_grad_interaction_none`` on a prebuilt
``_InteractionDesign`` and ``_ll_and_grad_none`` on a prepared ``_Point``
(the Bernstein design warmed into the cache first), so the figures cover one
objective-and-gradient evaluation as a fit performs it. Time: median of 51
calls after 5 warm-ups. Memory: the ``tracemalloc`` peak of one call above the
memory traced before it.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
import warnings
from collections.abc import Callable

import numpy as np
import scipy

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import (
    _exact_point,
    _get_dist,
    _InteractionDesign,
    _ll_and_grad_interaction_none,
    _ll_and_grad_none,
)


def _measure(call: Callable[[], object]) -> dict[str, float]:
    for _ in range(5):
        call()
    times = []
    for _ in range(51):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    base, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    call()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "median_ms": 1e3 * statistics.median(times),
        "peak_mib": (peak - base) / 2**20,
    }


def _interaction(n: int, p: int, q: int) -> Callable[[], object]:
    rng = np.random.default_rng(0)
    y = rng.uniform(0.02, 0.98, n)
    x = rng.uniform(0.0, 1.0, (n, 1))
    xs = rng.normal(0.0, 0.5, (n, 1))
    basis = InteractionBasis(
        BernsteinBasis(p - 1, (0.0, 1.0)), BernsteinBasis(q - 1, (0.0, 1.0))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kron = _InteractionDesign.build(basis, y, x)
    base = np.cumsum(np.r_[-2.0, np.full(p - 1, 0.6)])
    theta = np.r_[np.repeat(base, q), 0.3]
    dist = _get_dist("normal")
    return lambda: _ll_and_grad_interaction_none(kron, theta, dist, scaling=xs)


def _shift(n: int, order: int) -> Callable[[], object]:
    rng = np.random.default_rng(1)
    y = rng.uniform(0.02, 0.98, n)
    X = rng.normal(0.0, 1.0, (n, 2))
    xs = rng.normal(0.0, 0.5, (n, 1))
    basis = BernsteinBasis(order, (0.0, 1.0))
    point = _exact_point(y, X, None, None, xs)
    theta = np.r_[np.cumsum(np.r_[-2.0, np.full(order, 0.6)]), 0.2, -0.1, 0.3]
    dist = _get_dist("normal")
    return lambda: _ll_and_grad_none(point, theta, basis, dist)


CASES = {
    "interaction_100000x28": lambda: _interaction(100_000, 7, 4),
    "shift_5000x7": lambda: _shift(5_000, 6),
    "shift_100000x7": lambda: _shift(100_000, 6),
}

if __name__ == "__main__":
    label, out = sys.argv[1], sys.argv[2]
    results = {name: _measure(make()) for name, make in CASES.items()}
    meta = {
        "label": label,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "machine": platform.machine(),
        "threads": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "loadavg": os.getloadavg(),
    }
    with open(out, "w") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=2)
    for name, r in results.items():
        print(
            f"{label:6s} {name:24s} {r['median_ms']:8.3f} ms  {r['peak_mib']:7.2f} MiB"
        )
