"""Cost of the relaxed feasible-range LPs on a pinned scaled fit (#272, A8).

ADR 0010 Decision 12 runs the range LPs over the relaxed scaled support
rows, with one δ column per free γ, on every fit with scaled support rows
and at least one pin. Per free basis coefficient that is up to three LP
sets (the relaxed rows for L₋, monotonicity with θ0 ≥ 0 for L₊, and
monotonicity alone for the upper end); per β two over the relaxed rows; one
more for max θ0.

Design: the #227 / #247 / #262 witness shape (exponential, Bernstein order
6, two normal covariates, constant offset 0.2) with one normal scale
covariate, θ6 pinned at 8.0 (θ0 unbounded above, so β and γ get no range),
and θ0 pinned at −0.1 (β, δ and γ ranges all run). #262 recorded 0.20 s
(n = 10⁴) and 2.15 s (n = 10⁵) for the forced set on the unscaled design;
A8 fails at more than twice that. Times are the median of 5 repetitions
on the tree chosen by ``PYTHONPATH``.

    PYTHONPATH=src python research/scaled-support-range/lp_cost.py
"""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy

from mltpy.optimizer import (
    OptimizerConfig,
    _feasible_ranges,
    _parameter_pins,
    _range_rows,
)

N_PARAMS = 7
REPS = 5
BUDGET = {10_000: 2 * 0.20, 100_000: 2 * 2.15}


def _median_time(fn: Callable[[], Any]) -> float:
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main() -> None:
    print(
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, {platform.machine()} {platform.system()}"
    )
    total = N_PARAMS + 3
    for n, config in (
        (n, OptimizerConfig(fixed_params=pin))
        for pin in ({6: 8.0}, {0: -0.1})
        for n in (10_000, 100_000)
    ):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(n, 2))
        Xs = rng.normal(size=(n, 1))
        offset = np.full(n, 0.2)

        def build(X: Any = X, Xs: Any = Xs, offset: Any = offset) -> Any:
            return _range_rows(
                N_PARAMS,
                total,
                nonneg_lower=True,
                X=X,
                offset=offset,
                q_s=1,
                X_scale=Xs,
            )

        build_time = _median_time(build)
        rows = build()
        pins_time = _median_time(lambda: _parameter_pins(config, N_PARAMS, rows))
        pins = _parameter_pins(config, N_PARAMS, rows)
        free = [j for j in range(total) if j not in pins]
        one = _median_time(lambda: _feasible_ranges(pins, rows, free[:1]))
        ranges = _feasible_ranges(pins, rows, free)
        verdict = "pass" if pins_time <= BUDGET[n] else "FAIL"
        print(
            f"{config.fixed_params}, n = {n:>6}: rows {build_time:.3f} s; "
            f"forced set {pins_time:.3f} s "
            f"(budget {BUDGET[n]:.2f} s: {verdict}); one profile range "
            f"{one:.3f} s; forced {sorted(set(pins) - set(config.fixed_params or {}))}"
        )
        print(
            "  ranges:", {j: tuple(round(v, 6) for v in r) for j, r in ranges.items()}
        )


if __name__ == "__main__":
    main()
