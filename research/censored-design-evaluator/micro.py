"""Per-evaluation microbenchmark for #300: a fit's NLL and NLL+gradient calls.

One process per source tree; ``run_all.sh`` sets the thread variables and
``PYTHONPATH``. Each configuration times the call a fit's objective makes on
its prepared design, on unit-sum solver weights:

* before (#220): ``_negative_log_likelihood_from_dist(..., design=design)``,
  which reruns ``_validate_likelihood_input`` and ``_CensoredDesign.check``
  on every call before the kernels;
* after (#300): ``design.nll(θ, dist)`` and ``design.nll_and_grad(θ, dist)``.

On the "before" tree it also times the per-call overhead alone (validation
plus the identity check), so its share of a call can be read off directly.
On the "after" tree it counts ``_validate_likelihood_input`` calls over the
timed evaluations, which must be zero.

Configurations: right and interval censoring; n in {200, 2000, 20000};
positive weights or 10% zero weights. Order 6 Bernstein basis, 3 covariates,
normal base (the triage measurement in #300).

Usage: ``python micro.py <out.json> <label>``.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import timeit
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy

from mltpy import likelihood
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import _CensoredDesign, _get_dist
from mltpy.variables import CensoredData, CensoringType

ORDER = 6
Q = 3
REPEAT = 7
TARGET_S = 0.2  # time per repeat


def _data(
    censoring: str, n: int, zero: bool
) -> tuple[CensoredData, CensoringType, np.ndarray, np.ndarray, BernsteinBasis]:
    rng = np.random.default_rng(300 + n + int(zero))
    X = rng.normal(size=(n, Q))
    y = np.exp(0.5 * X[:, 0] - 0.3 * X[:, 2] + rng.normal(scale=0.4, size=n))
    if censoring == "right":
        cd = CensoredData.right_censored(y, rng.uniform(size=n) < 0.3)
        kind = CensoringType.RIGHT
    else:
        pick = rng.choice(4, size=n, p=[0.4, 0.4, 0.1, 0.1])
        exact = np.where(pick == 0, y, np.nan)
        lower = np.where(pick == 2, -np.inf, np.where(pick == 1, 0.8 * y, y))
        upper = np.where(pick == 3, np.inf, np.where(pick == 1, 1.25 * y, y))
        cd = CensoredData(exact=exact, lower=lower, upper=upper)
        kind = CensoringType.INTERVAL
    # Every finite bound lies in the support: the largest is at most 1.25·y
    # (an interval's upper end; a right-open row's y is its lower end).
    hi = float(1.25 * y.max())
    w = np.ones(n)
    if zero:
        w[rng.choice(n, size=n // 10, replace=False)] = 0.0
    weights = w / w.sum()  # the solver objective's unit-sum weights
    return cd, kind, X, weights, BernsteinBasis(ORDER, (0.0, hi * 1.05))


def _time(fn: Callable[[], Any]) -> float:
    """Median seconds per call over ``REPEAT`` repeats."""
    timer = timeit.Timer(fn)
    number, _ = timer.autorange()
    number = max(1, int(number * TARGET_S / max(timer.timeit(number), 1e-9)))
    return statistics.median(t / number for t in timer.repeat(REPEAT, number))


def _config(censoring: str, n: int, zero: bool, after: bool) -> dict[str, Any]:
    cd, kind, X, w, basis = _data(censoring, n, zero)
    theta = np.r_[np.linspace(-2.0, 2.0, ORDER + 1), 0.3, -0.2, 0.1]
    dist = _get_dist("normal")
    row: dict[str, Any] = {"censoring": censoring, "n": n, "zero_weights": zero}
    if after:
        design = _CensoredDesign.build(basis, cd, kind, X, w, None, None)
        calls = [0]
        original = likelihood._validate_likelihood_input

        def counted(*args: Any) -> None:
            calls[0] += 1
            original(*args)

        likelihood._validate_likelihood_input = counted  # type: ignore[assignment]
        try:
            row["nll_s"] = _time(lambda: design.nll(theta, dist))
            row["nll_grad_s"] = _time(lambda: design.nll_and_grad(theta, dist))
        finally:
            likelihood._validate_likelihood_input = original  # type: ignore[assignment]
        row["validations_during_evaluation"] = calls[0]
        return row
    nll_from_dist = likelihood._negative_log_likelihood_from_dist
    design = _CensoredDesign.build(cd, kind, X, w, None, None)  # type: ignore[call-arg]

    def call(gradient: bool) -> Any:
        return nll_from_dist(
            theta, basis, cd, X, kind, gradient, dist, weights=w, design=design
        )

    def overhead() -> None:
        likelihood._validate_likelihood_input(basis, cd, X, w, None, kind)
        design.check(cd, kind, X, w, None, None)  # type: ignore[attr-defined]

    row["nll_s"] = _time(lambda: call(False))
    row["nll_grad_s"] = _time(lambda: call(True))
    row["overhead_s"] = _time(overhead)
    return row


def main(argv: list[str]) -> None:
    out, label = argv[1:3]
    after = hasattr(_CensoredDesign, "nll_and_grad")
    import mltpy

    record: dict[str, Any] = {
        "label": label,
        "api": "design methods (#300)" if after else "dispatcher + design (#220)",
        "mltpy": mltpy.__file__,
        "revision": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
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
        "rows": [
            _config(censoring, n, zero, after)
            for censoring in ("right", "interval")
            for n in (200, 2000, 20000)
            for zero in (False, True)
        ],
    }
    with open(out, "w") as fh:
        json.dump(record, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv)
