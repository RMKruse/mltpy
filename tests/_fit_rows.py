"""One fit's rows for tests: ``FitRows.shift`` and its SciPy views (#316).

The rows every solver and the gate read come from ``_rows.FitRows``; tests of
the row blocks build them the same way, through :func:`shift_rows`.
:func:`scipy_rows` reads linear SciPy constraints back as matrices.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint

from mltpy._rows import FitRows


def shift_rows(
    n_params: int,
    lower: float | None = None,
    upper: float | None = None,
    *,
    total_params: int | None = None,
    nonneg_lower: bool = False,
    X: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    X_scale: np.ndarray | None = None,
    fixed_params: dict[int, float] | None = None,
) -> FitRows:
    """``FitRows.shift`` of a fit with these pins and this design.

    ``total_params`` defaults to ``n_params``; ``X_scale`` is the scaling
    design, whose column count is ``q_s``.
    """
    return FitRows.shift(
        fixed_params=fixed_params,
        lower=lower,
        upper=upper,
        n_params=n_params,
        total_params=n_params if total_params is None else total_params,
        nonneg_lower=nonneg_lower,
        X=X,
        offset=offset,
        scaling=X_scale,
    )


def scipy_rows(
    constraints: list[Any], total: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(A, b, C, d)`` of linear SciPy constraints, ``A θ ≥ b``, ``C θ = d``."""
    zero = np.zeros(total)
    A, b, C, d = [], [], [], []
    for con in constraints:
        assert not isinstance(con, NonlinearConstraint)
        if isinstance(con, LinearConstraint):
            rows = np.atleast_2d(np.asarray(con.A, dtype=np.float64))
            lb = np.broadcast_to(con.lb, rows.shape[:1])
            ub = np.broadcast_to(con.ub, rows.shape[:1])
            if np.array_equal(lb, ub):
                C.append(rows)
                d.append(lb)
            else:
                assert np.all(np.isinf(ub))
                A.append(rows)
                b.append(lb)
            continue
        rows = np.atleast_2d(np.asarray(con["jac"](zero), dtype=np.float64))
        rhs = -np.atleast_1d(np.asarray(con["fun"](zero), dtype=np.float64))
        (C if con["type"] == "eq" else A).append(rows)
        (d if con["type"] == "eq" else b).append(rhs)

    def stack(blocks: list[np.ndarray], width: int | None) -> np.ndarray:
        if blocks:
            return np.concatenate(blocks)
        return np.zeros((0, width)) if width else np.zeros(0)

    return stack(A, total), stack(b, None), stack(C, total), stack(d, None)
