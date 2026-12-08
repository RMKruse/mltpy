"""Seeded replay: fits Decision 12 must leave bit for bit (#272, A7).

ADR 0010 Decision 12 changes only fits with scaled (nonlinear) exponential
support rows that carry a pin, and profiles on scaled fits; the auglag box
of its implementation record changes only scaled exponential auglag fits
with a pin on θ0, β or γ. Every fit without scaled support rows, and every
scaled fit without pins, must replay bit for bit. This script runs #262's
corpus (``research/forced-coefficients/replay.py``: designs without linear
support rows but with pins, including a scaled one pinned on θ2, and linear
support rows without pins, with three profiles) plus unpinned scaled
designs, on the tree selected by ``PYTHONPATH``:

    PYTHONPATH=<base src> python replay.py base.json
    PYTHONPATH=<change src> python replay.py change.json
    python replay.py --compare base.json change.json

Every fit passes ``random_state=0``.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

_HERE = pathlib.Path(__file__).parent
_spec = importlib.util.spec_from_file_location(
    "replay262", _HERE.parent / "forced-coefficients" / "replay.py"
)
assert _spec is not None and _spec.loader is not None
replay262 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay262)

SOLVERS = replay262.SOLVERS


def _scaled_designs() -> dict[str, Callable[[str], Any]]:
    """Unpinned fits with the nonlinear scaled support block."""
    from mltpy import MLT, OptimizerConfig
    from mltpy.variables import CensoredData, CensoringType

    rng = np.random.default_rng(2720)
    n = 120
    x = rng.normal(size=(n, 2))
    xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(0.3 * x[:, 0]))
    off = rng.uniform(0.0, 0.3, size=n)
    censored = rng.uniform(size=n) < 0.3
    y_right = CensoredData.right_censored(y, censored)
    # The #240 scaled vertex (n = 1000, order 6, offset 0.2).
    rv = np.random.default_rng(1)
    Xv = rv.normal(size=(1000, 2))
    Xsv = rv.normal(size=(1000, 1))
    yv = rv.exponential(scale=np.exp(-0.3 * Xv[:, 0] + 0.2 * Xv[:, 1]))

    def mlt(s: str, censoring: CensoringType = CensoringType.NONE) -> Any:
        return MLT(
            order=4,
            support=(0.0, float(y.max() + 0.1)),
            censoring=censoring,
            base_distribution="exponential",
            scaling=xs,
            optimizer_config=OptimizerConfig(solver=s, random_state=0),
        )

    return {
        "exp_scaled_shift": lambda s: mlt(s).fit(y, x),
        "exp_scaled_shift_offset": lambda s: mlt(s).fit(y, x, offset=off),
        "exp_scaled_offset_only": lambda s: mlt(s).fit(y, offset=off),
        "exp_scaled_shift_right": lambda s: mlt(s, CensoringType.RIGHT).fit(y_right, x),
        "exp_scaled_vertex": lambda s: MLT(
            order=6,
            support=(0.0, float(yv.max()) * 1.01),
            base_distribution="exponential",
            scaling=Xsv,
            optimizer_config=OptimizerConfig(solver=s, random_state=0),
        ).fit(yv, Xv, offset=np.full(1000, 0.2)),
    }


def run(path: str) -> None:
    import mltpy

    records: dict[str, Any] = {"mltpy": mltpy.__file__}
    designs = {**replay262._designs(), **_scaled_designs()}
    for name, fit in designs.items():
        for solver in SOLVERS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fit(solver)
            records[f"{name}/{solver}"] = replay262._record(
                model, name in replay262.PROFILED
            )
            print(name, solver, records[f"{name}/{solver}"]["verdict"], flush=True)
    with open(path, "w") as fh:
        json.dump(records, fh, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(replay262.compare(sys.argv[2], sys.argv[3]))
    run(sys.argv[1])
