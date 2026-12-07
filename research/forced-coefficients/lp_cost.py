"""Cost of the feasible-range LP on a pinned support-row fit (#262).

ADR 0010 Decision 10 runs two HiGHS LPs per free basis or shift coefficient
on every fit with linear exponential support rows and at least one pin.
optimize() derives the forced set once and fit() once more for the fixed
indices; each profile coefficient adds two LPs for its range (Decision 11).

Design: exponential, Bernstein order 6, two normal covariates, constant
offset 0.2 (the #227 / #247 witness shape), θ6 pinned at 8.0: 6 free basis
and 2 shift coefficients, 16 LPs over n support rows plus 6 monotonicity
rows. Times are the median of 5 repetitions on the tree chosen by
``PYTHONPATH``.

    PYTHONPATH=src python research/forced-coefficients/lp_cost.py
"""

from __future__ import annotations

import platform
import statistics
import time

import numpy as np
import scipy

from mltpy.optimizer import (
    OptimizerConfig,
    _feasible_ranges,
    _linear_support_rows,
    _parameter_pins,
)

N_PARAMS = 7
REPS = 5


def _median_time(fn) -> float:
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
    config = OptimizerConfig(fixed_params={6: 8.0})
    for n in (10_000, 100_000):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(n, 2))
        offset = np.full(n, 0.2)
        build = _median_time(
            lambda: _linear_support_rows(
                N_PARAMS,
                N_PARAMS + 2,
                nonneg_lower=True,
                X=X,
                offset=offset,
                q_s=0,
                X_scale=None,
            )
        )
        rows = _linear_support_rows(
            N_PARAMS,
            N_PARAMS + 2,
            nonneg_lower=True,
            X=X,
            offset=offset,
            q_s=0,
            X_scale=None,
        )
        assert rows is not None
        pins_time = _median_time(lambda: _parameter_pins(config, N_PARAMS, rows))
        pins = _parameter_pins(config, N_PARAMS, rows)
        one = _median_time(lambda: _feasible_ranges(pins, rows, [7]))
        ranges = _feasible_ranges(pins, rows, list(range(6)) + [7, 8])
        print(
            f"n = {n:>6}: rows {build:.3f} s; forced set (16 LPs) "
            f"{pins_time:.3f} s; one profile range (2 LPs) {one:.3f} s; "
            f"forced {sorted(set(pins) - {6})}"
        )
        print(
            "  ranges:", {j: tuple(round(v, 6) for v in r) for j, r in ranges.items()}
        )


if __name__ == "__main__":
    main()
