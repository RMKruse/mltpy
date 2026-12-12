"""One fit's constraint rows and pins: ``_rows.FitRows`` (issue #296).

``FitRows`` is the single source of the rows the gate judges and the rows each
solver solves. ``.matrices`` is the Reduced row set (``GLOSSARY.md``):
``A_ineq = [D; support]``, ``C_eq = [boundary; pins]``. SciPy removes the pin
rows' coefficients from its free vector instead, so ``.scipy(solver)`` holds
exactly the rows of ``.matrices`` that are not pin rows.

A boundary row (``lower`` / ``upper``) whose coefficient a pin row already
fixes is dropped, on every solver path: before #296 auglag kept both, so its
``C_eq`` held the row e_0 twice when ``lower=-3`` and ``fixed_params={0: -3}``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, NonlinearConstraint

from mltpy._rows import FitRows
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.constraints import (
    build_constraint_matrices,
    build_constraint_matrices_interaction,
    build_constraints,
)
from mltpy.optimizer import OptimizerConfig, _optimize

SOLVERS = ("auglag", "slsqp", "trust-constr")
ORDER = 4
N_PARAMS = ORDER + 1

# (bound, pin): a boundary pin and a fixed_params entry on the same coefficient.
BOUND_AND_PIN: dict[str, dict[str, Any]] = {
    "lower": {"lower": -3.0, "fixed_params": {0: -3.0}},
    "upper": {"upper": 3.0, "fixed_params": {ORDER: 3.0}},
}
PIN_ONLY: dict[str, dict[str, Any]] = {
    "lower": {"fixed_params": {0: -3.0}},
    "upper": {"fixed_params": {ORDER: 3.0}},
}


def _shift_rows(
    pins: dict[str, Any], *, exponential: bool = False, q: int = 1
) -> FitRows:
    X = np.linspace(0.5, 2.0, 7)[:, None] * np.ones((1, q))
    return FitRows.shift(
        fixed_params=pins.get("fixed_params"),
        lower=pins.get("lower"),
        upper=pins.get("upper"),
        n_params=N_PARAMS,
        total_params=N_PARAMS + q,
        nonneg_lower=exponential,
        X=X,
        offset=None,
        scaling=None,
    )


def _scipy_rows(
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


class TestShiftBoundAndPin:
    """A bound and a pin on one coefficient give one equality row."""

    @pytest.mark.parametrize("exponential", [False, True])
    @pytest.mark.parametrize("case", sorted(BOUND_AND_PIN))
    def test_c_eq_has_no_duplicate_row(self, case, exponential):
        rows = _shift_rows(BOUND_AND_PIN[case], exponential=exponential)
        C = rows.matrices.C_eq
        assert C.shape[0] == 1
        assert np.unique(C, axis=0).shape[0] == C.shape[0]
        index = 0 if case == "lower" else ORDER
        np.testing.assert_array_equal(C[0], np.eye(N_PARAMS + 1)[index])

    @pytest.mark.parametrize("exponential", [False, True])
    @pytest.mark.parametrize("case", sorted(BOUND_AND_PIN))
    def test_matches_pin_only_rows(self, case, exponential):
        both = _shift_rows(BOUND_AND_PIN[case], exponential=exponential).matrices
        pin = _shift_rows(PIN_ONLY[case], exponential=exponential).matrices
        for name in ("A_ineq", "b_ineq", "C_eq", "d_eq"):
            np.testing.assert_array_equal(getattr(both, name), getattr(pin, name))

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    @pytest.mark.parametrize("exponential", [False, True])
    @pytest.mark.parametrize(
        "pins",
        [*BOUND_AND_PIN.values(), {"lower": -3.0}, {"lower": -3.0, "upper": 3.0}],
        ids=["lower-pin", "upper-pin", "lower", "lower-upper"],
    )
    def test_scipy_holds_the_non_pin_rows_of_matrices(self, pins, exponential, solver):
        rows = _shift_rows(pins, exponential=exponential)
        cm = rows.matrices
        A, b, C, d = _scipy_rows(rows.scipy(solver), rows.total_params)
        n_pin = len(rows.pin_rows)
        np.testing.assert_array_equal(A, cm.A_ineq)
        np.testing.assert_array_equal(b, cm.b_ineq)
        np.testing.assert_array_equal(C, cm.C_eq[: cm.C_eq.shape[0] - n_pin])
        np.testing.assert_array_equal(d, cm.d_eq[: cm.d_eq.shape[0] - n_pin])
        # The pin rows are exactly the coefficients SciPy removes.
        split = rows.scipy_split
        if n_pin:
            assert split is not None
            np.testing.assert_array_equal(
                cm.C_eq[cm.C_eq.shape[0] - n_pin :],
                np.eye(rows.total_params)[list(rows.pin_rows)],
            )
            assert sorted(rows.pin_rows) == split[1].tolist()
        else:
            assert split is None


class TestShiftViews:
    def test_without_pins_matches_the_public_builders(self):
        rows = _shift_rows({}, exponential=True, q=2)
        X = np.linspace(0.5, 2.0, 7)[:, None] * np.ones((1, 2))
        kwargs = dict(total_params=N_PARAMS + 2, nonneg_lower=True, X=X)
        cm = build_constraint_matrices(N_PARAMS, **kwargs)
        for name in ("A_ineq", "b_ineq", "C_eq", "d_eq"):
            np.testing.assert_array_equal(
                getattr(rows.matrices, name), getattr(cm, name)
            )
        for solver in ("slsqp", "trust-constr"):
            ours = _scipy_rows(rows.scipy(solver), N_PARAMS + 2)
            theirs = _scipy_rows(
                build_constraints(N_PARAMS, solver=solver, **kwargs), N_PARAMS + 2
            )
            for a, b in zip(ours, theirs, strict=True):
                np.testing.assert_array_equal(a, b)
        assert rows.pins == {} and rows.pin_rows == {} and rows.forced == {}
        assert rows.range_rows is None and rows.scipy_split is None
        np.testing.assert_array_equal(rows.mono_rows, np.arange(ORDER))

    def test_squeezed_pins_are_pin_rows_and_drop_their_rows(self):
        rows = _shift_rows({"fixed_params": {3: 1.0, 1: 1.0}})
        assert rows.pin_rows == {1: 1.0, 2: 1.0, 3: 1.0}
        assert rows.pins == {1: 1.0, 2: 1.0, 3: 1.0}
        # D rows 1 (θ2 − θ1) and 2 (θ3 − θ2) touch only fixed coefficients.
        np.testing.assert_array_equal(rows.mono_rows, [0, 3])
        assert rows.matrices.A_ineq.shape[0] == 2
        np.testing.assert_array_equal(rows.matrices.d_eq, [1.0, 1.0, 1.0])

    def test_user_pin_order_is_kept_without_squeeze(self):
        rows = _shift_rows({"fixed_params": {3: 2.0, 1: 1.0}})
        assert list(rows.pin_rows) == [3, 1]
        np.testing.assert_array_equal(rows.matrices.d_eq, [2.0, 1.0])

    def test_forced_coefficient_is_a_pin_row(self):
        # Exponential, no covariates: θ0 ≥ 0 and θ1 = 0 force θ0 = 0.
        rows = FitRows.shift(
            fixed_params={1: 0.0},
            lower=None,
            upper=None,
            n_params=3,
            total_params=3,
            nonneg_lower=True,
            X=None,
            offset=None,
            scaling=None,
        )
        assert rows.forced == {0: 0.0}
        assert rows.pin_rows == {0: 0.0, 1: 0.0}
        assert rows.range_rows is not None
        np.testing.assert_array_equal(rows.matrices.C_eq, np.eye(3)[[0, 1]])


class TestInteraction:
    @pytest.mark.parametrize("exponential", [False, True])
    def test_wraps_the_interaction_matrices(self, exponential):
        basis = InteractionBasis(
            BernsteinBasis(order=3, support=(0.0, 1.0)), OneHotBasis(K=2)
        )
        X = np.array([0, 1, 1, 0])
        rows = FitRows.interaction(
            basis, q_s=0, nonneg_lower=exponential, X=X, offset=None
        )
        cm = build_constraint_matrices_interaction(
            basis, nonneg_lower=exponential, X=X if exponential else None
        )
        for name in ("A_ineq", "b_ineq", "C_eq", "d_eq"):
            np.testing.assert_array_equal(
                getattr(rows.matrices, name), getattr(cm, name)
            )
        assert rows.pins == {} and rows.pin_rows == {} and rows.scipy_split is None
        for solver in ("slsqp", "trust-constr"):
            A, b, C, _ = _scipy_rows(rows.scipy(solver), rows.total_params)
            np.testing.assert_array_equal(A, cm.A_ineq)
            np.testing.assert_array_equal(b, cm.b_ineq)
            assert C.shape[0] == 0


@pytest.fixture(scope="module")
def normal_data() -> np.ndarray:
    return np.random.default_rng(296).normal(size=60)


@pytest.mark.parametrize("case", sorted(BOUND_AND_PIN))
@pytest.mark.parametrize("solver", SOLVERS)
def test_bound_and_pin_fit_equals_pin_only_fit(normal_data, solver, case):
    """A bound on a pinned coefficient changes nothing the solvers see.

    Both fits start from one point that holds both pins: ``lower`` and
    ``upper`` also move the default linear start (``_initial_theta``), which
    alone moves SciPy's θ̂ by up to 4e-6 here. From one start, every solver
    sees the same rows, so SciPy's θ̂ agree bit for bit. Before #296 auglag's
    rows held the boundary row and the pin row both.
    """
    basis = BernsteinBasis(order=ORDER, support=(-4.0, 4.0))
    start = np.linspace(-3.0, 3.0, N_PARAMS)

    def fit(pins: dict[str, Any]) -> Any:
        config = OptimizerConfig(solver=solver, random_state=0, **pins)
        return _optimize(basis, normal_data, config=config, theta_start=start)

    both, pin = fit(BOUND_AND_PIN[case]), fit(PIN_ONLY[case])
    assert both.verification["verdict"] == "verified"
    assert pin.verification["verdict"] == "verified"
    if solver == "auglag":
        np.testing.assert_allclose(both.theta, pin.theta, rtol=1e-6, atol=1e-10)
        for result in (both, pin):
            assert result.constraint_C_eq is not None
            assert result.constraint_C_eq.shape[0] == 1
            assert result.lambda_eq is not None and result.lambda_eq.shape == (1,)
    else:
        np.testing.assert_array_equal(both.theta, pin.theta)
