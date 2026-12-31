"""Tests for mltpy.constraints: monotonicity, boundary and support rows.

Every row block is tested as a fit builds it, through ``_rows.FitRows``
(:func:`_fit_rows.shift_rows`), so the rows pinned here are the rows the gate
judges and each solver solves (#316). Only an explicit ``forced`` set, which a
fit derives from its range LPs, is passed to the row parts directly
(``_constraint_parts(...).reduced``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _fit_rows import shift_rows
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import LinearConstraint, minimize

from mltpy.constraints import (
    ConstantRowError,
    ConstraintMatrices,
    MonotonicityConstraint,
    _constraint_parts,
    _difference_matrix,
    fixed_only_rows,
)

SOLVERS = ("slsqp", "trust-constr")

# ---------------------------------------------------------------------------
# MonotonicityConstraint — matrix
# ---------------------------------------------------------------------------


class TestMonotonicityMatrix:
    def test_shape(self):
        D = MonotonicityConstraint(4).as_matrix()
        assert D.shape == (3, 4)

    def test_exact_values_n4(self):
        D = MonotonicityConstraint(4).as_matrix()
        expected = np.array(
            [
                [-1, 1, 0, 0],
                [0, -1, 1, 0],
                [0, 0, -1, 1],
            ],
            dtype=float,
        )
        np.testing.assert_array_equal(D, expected)

    def test_shape_general(self):
        for n in range(2, 8):
            D = MonotonicityConstraint(n).as_matrix()
            assert D.shape == (n - 1, n)

    def test_ascending_theta_satisfies(self):
        D = MonotonicityConstraint(5).as_matrix()
        theta = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        assert np.all(D @ theta >= 0)

    def test_equal_theta_satisfies(self):
        D = MonotonicityConstraint(4).as_matrix()
        theta = np.array([2.0, 2.0, 2.0, 2.0])
        np.testing.assert_array_equal(D @ theta, 0.0)

    def test_descending_theta_violates(self):
        D = MonotonicityConstraint(4).as_matrix()
        theta = np.array([4.0, 3.0, 2.0, 1.0])
        assert np.all(D @ theta < 0)

    def test_n_params_0_raises(self):
        with pytest.raises(ValueError, match="n_params"):
            MonotonicityConstraint(0)

    def test_n_params_1_empty_matrix(self):
        # K=2 ordinal models need n_params == 1: one cutpoint, no
        # monotonicity rows.  Matrix shape is (0, 1); D @ theta is empty.
        D = MonotonicityConstraint(1).as_matrix()
        assert D.shape == (0, 1)
        assert (D @ np.array([1.0])).shape == (0,)

    def test_returns_copy(self):
        mc = MonotonicityConstraint(3)
        D1 = mc.as_matrix()
        D1[0, 0] = 999.0
        D2 = mc.as_matrix()
        assert D2[0, 0] != 999.0


class TestDifferenceMatrix:
    """``_difference_matrix`` is the one builder of ``D`` (#316)."""

    @pytest.mark.parametrize("n_params", [1, 2, 5])
    @pytest.mark.parametrize("pad", [0, 3])
    def test_padded_with_zero_columns(self, n_params, pad):
        D = _difference_matrix(n_params, n_params + pad)
        assert D.shape == (n_params - 1, n_params + pad)
        assert D.dtype == np.float64
        np.testing.assert_array_equal(
            D[:, :n_params], MonotonicityConstraint(n_params).as_matrix()
        )
        np.testing.assert_array_equal(D[:, n_params:], 0.0)

    def test_default_width_is_n_params(self):
        np.testing.assert_array_equal(
            _difference_matrix(4), MonotonicityConstraint(4).as_matrix()
        )

    @pytest.mark.parametrize("n_params", [1, 2, 3, 5, 10])
    @pytest.mark.parametrize("pad", [0, 2])
    def test_fit_rows_hold_it_alone(self, n_params, pad):
        """Without pins or support rows a fit's rows are ``D θ ≥ 0`` only,
        padded with zero β columns; no equality row."""
        total = n_params + pad
        rows = shift_rows(n_params, total_params=total)
        cm = rows.matrices
        assert isinstance(cm, ConstraintMatrices)
        np.testing.assert_array_equal(cm.A_ineq, _difference_matrix(n_params, total))
        np.testing.assert_array_equal(cm.b_ineq, np.zeros(max(n_params - 1, 0)))
        assert cm.C_eq.shape == (0, total) and cm.d_eq.shape == (0,)
        assert cm.nonlinear_ineq is None
        np.testing.assert_array_equal(rows.mono_rows, np.arange(n_params - 1))


# ---------------------------------------------------------------------------
# Boundary rows: lower / upper
# ---------------------------------------------------------------------------


class TestBoundaryRows:
    """``lower`` pins θ[0] and ``upper`` θ[n_params − 1], as equality rows
    of ``matrices`` (``C_eq``, ``lower`` first) and of each SciPy form."""

    def test_no_boundary_returns_zero_row_c_eq(self):
        cm = shift_rows(4).matrices
        assert isinstance(cm, ConstraintMatrices)
        assert cm.C_eq.shape == (0, 4)
        assert cm.d_eq.shape == (0,)
        assert cm.nonlinear_ineq is None

    def test_lower_only_one_row(self):
        cm = shift_rows(4, lower=0.0).matrices
        assert cm.C_eq.shape == (1, 4)
        theta = np.array([0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(cm.C_eq @ theta - cm.d_eq, 0.0)
        np.testing.assert_array_equal(cm.C_eq[0], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(cm.d_eq, [0.0])

    def test_upper_only_one_row(self):
        cm = shift_rows(4, upper=5.0).matrices
        assert cm.C_eq.shape == (1, 4)
        theta = np.array([1.0, 2.0, 3.0, 5.0])
        np.testing.assert_allclose(cm.C_eq @ theta - cm.d_eq, 0.0)
        np.testing.assert_array_equal(cm.C_eq[0], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_array_equal(cm.d_eq, [5.0])

    def test_both_bounds_two_rows(self):
        cm = shift_rows(4, lower=1.0, upper=4.0).matrices
        assert cm.C_eq.shape == (2, 4)
        theta = np.array([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(cm.C_eq @ theta - cm.d_eq, 0.0)
        np.testing.assert_array_equal(cm.d_eq, [1.0, 4.0])

    @pytest.mark.parametrize(
        ("bounds", "theta", "residual"),
        [
            ({"lower": 1.0}, [2.0, 2.0, 3.0, 4.0], [1.0]),
            ({"upper": 3.0}, [1.0, 2.0, 3.0, 5.0], [2.0]),
        ],
    )
    def test_residual_non_zero(self, bounds, theta, residual):
        rows = shift_rows(4, **bounds)
        cm = rows.matrices
        theta = np.array(theta)
        np.testing.assert_allclose(cm.C_eq @ theta - cm.d_eq, residual)
        (eq,) = [c for c in rows.scipy("slsqp") if c["type"] == "eq"]
        np.testing.assert_allclose(eq["fun"](theta), residual[0])
        np.testing.assert_array_equal(eq["jac"](theta), cm.C_eq[0])

    def test_total_params_pads_c_eq(self):
        # With beta entries, equality rows are padded with zero columns so
        # they apply to the Bernstein block only.  upper still points at
        # theta[n_params-1], not the last column of the padded vector.
        cm = shift_rows(4, lower=0.0, upper=1.0, total_params=6).matrices
        assert cm.C_eq.shape == (2, 6)
        np.testing.assert_array_equal(cm.C_eq[:, 4:], 0.0)
        theta = np.array([0.0, 0.5, 0.8, 1.0, 99.0, 99.0])
        np.testing.assert_allclose(cm.C_eq @ theta - cm.d_eq, 0.0)

    def test_total_params_preserves_monotonicity_padding(self):
        cm = shift_rows(4, lower=0.0, total_params=6).matrices
        assert cm.A_ineq.shape == (3, 6)
        np.testing.assert_array_equal(cm.A_ineq[:, 4:], 0.0)

    @pytest.mark.parametrize(
        "lower,upper,expected_rows",
        [(None, None, 0), (0.0, None, 1), (None, 1.0, 1), (0.0, 1.0, 2)],
    )
    def test_row_count(self, lower, upper, expected_rows):
        cm = shift_rows(5, lower=lower, upper=upper).matrices
        assert cm.C_eq.shape[0] == expected_rows
        assert cm.d_eq.shape == (expected_rows,)

    def test_slsqp_one_eq_dict_per_boundary_row(self):
        cons = shift_rows(4, lower=1.0, upper=4.0, total_params=6).scipy("slsqp")
        eq = [c for c in cons if c["type"] == "eq"]
        assert len(eq) == 2
        theta = np.array([1.0, 2.0, 3.0, 4.0, 99.0, 99.0])
        for c in eq:
            np.testing.assert_allclose(c["fun"](theta), 0.0)
        np.testing.assert_array_equal(eq[0]["jac"](theta), np.eye(6)[0])
        np.testing.assert_array_equal(eq[1]["jac"](theta), np.eye(6)[3])

    def test_trust_constr_equality_linear_constraint(self):
        cons = shift_rows(4, lower=1.0, upper=4.0, total_params=6).scipy("trust-constr")
        lc = cons[-1]
        assert isinstance(lc, LinearConstraint)
        np.testing.assert_array_equal(lc.lb, lc.ub)
        np.testing.assert_array_equal(lc.lb, [1.0, 4.0])
        A = np.asarray(lc.A)
        assert A.shape == (2, 6)
        np.testing.assert_array_equal(A[:, 4:], 0.0)


# ---------------------------------------------------------------------------
# SciPy forms
# ---------------------------------------------------------------------------


def _qp(target: np.ndarray) -> dict[str, Any]:
    """``min ‖θ − target‖²`` as SciPy's ``fun`` / ``jac``."""
    return {
        "fun": lambda t: np.sum((t - target) ** 2),
        "jac": lambda t: 2 * (t - target),
    }


class TestScipyForms:
    def test_slsqp_returns_list_of_dicts(self):
        result = shift_rows(4).scipy("slsqp")
        assert isinstance(result, list)
        assert all(isinstance(c, dict) for c in result)

    def test_trust_constr_returns_list_of_lc(self):
        result = shift_rows(4).scipy("trust-constr")
        assert isinstance(result, list)
        assert all(isinstance(c, LinearConstraint) for c in result)

    @pytest.mark.parametrize(
        ("bounds", "slsqp", "trust_constr"),
        [
            ({}, 1, 1),  # monotonicity only
            ({"lower": 0.0}, 2, 2),  # mono + lower boundary
            ({"lower": 0.0, "upper": 1.0}, 3, 2),  # 2 dicts, 1 LinearConstraint
        ],
    )
    def test_lengths(self, bounds, slsqp, trust_constr):
        rows = shift_rows(5, **bounds)
        assert len(rows.scipy("slsqp")) == slsqp
        assert len(rows.scipy("trust-constr")) == trust_constr

    def test_minimize_slsqp_enforces_monotonicity(self):
        """Constrained QP: nearest monotone vector to a descending target."""
        target = np.array([4.0, 3.0, 2.0, 1.0])
        result = minimize(
            x0=target,
            method="SLSQP",
            constraints=shift_rows(4).scipy("slsqp"),
            **_qp(target),
        )
        assert result.success, result.message
        assert np.all(np.diff(result.x) >= -1e-6)

    def test_minimize_trust_constr_enforces_monotonicity(self):
        target = np.array([5.0, 3.0, 4.0, 1.0])
        result = minimize(
            x0=np.zeros(4),
            method="trust-constr",
            constraints=shift_rows(4).scipy("trust-constr"),
            **_qp(target),
        )
        assert result.success or result.status in (1, 2)
        assert np.all(np.diff(result.x) >= -1e-5)

    @pytest.mark.parametrize("n_beta", [0, 2])
    def test_minimize_slsqp_with_boundary_rows(self, n_beta):
        """Boundary rows hold end-to-end, with and without β entries."""
        n_params = 4
        rows = shift_rows(n_params, lower=0.0, upper=1.0, total_params=4 + n_beta)
        target = np.concatenate([np.array([4.0, 3.0, 2.0, 1.0]), np.zeros(n_beta)])
        result = minimize(
            x0=np.concatenate([np.array([0.0, 0.3, 0.6, 1.0]), np.zeros(n_beta)]),
            method="SLSQP",
            constraints=rows.scipy("slsqp"),
            **_qp(target),
        )
        assert result.success, result.message
        assert np.all(np.diff(result.x[:n_params]) >= -1e-6)
        np.testing.assert_allclose(result.x[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(result.x[n_params - 1], 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Exponential support rows (ADR 0005)
# ---------------------------------------------------------------------------


class TestSupportRows:
    def test_no_covariates_single_row(self):
        """Without X, nonneg_lower adds one inequality theta[0] >= 0."""
        rows = shift_rows(4, nonneg_lower=True)
        cm = rows.matrices
        assert cm.A_ineq.shape == (3 + 1, 4)
        np.testing.assert_array_equal(cm.A_ineq[-1], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(cm.b_ineq, np.zeros(4))
        result = rows.scipy("slsqp")
        assert len(result) == 2  # monotonicity + single support row
        feasible = np.array([0.0, 1.0, 2.0, 3.0])
        infeasible = np.array([-0.1, 1.0, 2.0, 3.0])
        assert np.all(result[1]["fun"](feasible) >= 0)
        assert np.any(result[1]["fun"](infeasible) < 0)

    def test_covariates_one_row_per_observation(self):
        """With X, row i encodes theta_b[0] + X_i @ beta >= 0."""
        n_params = 4
        X = np.array([[1.0, -0.5], [-2.0, 0.3], [0.5, 1.0]])
        total = n_params + X.shape[1]
        rows = shift_rows(n_params, total_params=total, nonneg_lower=True, X=X)
        cm = rows.matrices
        n_mono = n_params - 1
        assert cm.A_ineq.shape == (n_mono + X.shape[0], total)
        support = cm.A_ineq[n_mono:]
        np.testing.assert_array_equal(support[:, 0], 1.0)
        np.testing.assert_array_equal(support[:, 1:n_params], 0.0)
        np.testing.assert_array_equal(support[:, n_params:], X)
        np.testing.assert_array_equal(cm.b_ineq, 0.0)

        result = rows.scipy("slsqp")
        assert len(result) == 2  # monotonicity + support
        theta_b = np.array([0.5, 1.0, 2.0, 3.0])
        # With beta = 0, each row evaluates to theta_b[0] = 0.5 >= 0.
        theta = np.concatenate([theta_b, np.zeros(2)])
        np.testing.assert_allclose(result[1]["fun"](theta), [0.5, 0.5, 0.5])
        # beta = (1, 0): row 1 = 0.5 + (-2)*1 = -1.5 < 0 (infeasible).
        theta = np.concatenate([theta_b, [1.0, 0.0]])
        vals = result[1]["fun"](theta)
        np.testing.assert_allclose(vals, [1.5, -1.5, 1.0])
        np.testing.assert_allclose((cm.A_ineq @ theta - cm.b_ineq)[n_mono:], vals)

    def test_covariates_jacobian_matches_support_matrix(self):
        n_params = 3
        X = np.array([[0.7, -1.2], [0.1, 2.0]])
        total = n_params + X.shape[1]
        rows = shift_rows(n_params, total_params=total, nonneg_lower=True, X=X)
        jac = rows.scipy("slsqp")[1]["jac"](np.zeros(total))
        expected = np.zeros((X.shape[0], total))
        expected[:, 0] = 1.0
        expected[:, n_params:] = X
        np.testing.assert_array_equal(jac, expected)

    def test_trust_constr_covariates(self):
        """trust-constr gets a LinearConstraint with n_obs rows."""
        n_params = 3
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
        total = n_params + X.shape[1]
        rows = shift_rows(n_params, total_params=total, nonneg_lower=True, X=X)
        result = rows.scipy("trust-constr")
        assert len(result) == 2  # monotonicity + support
        support = result[1]
        assert isinstance(support, LinearConstraint)
        assert support.A.shape == (X.shape[0], total)
        np.testing.assert_array_equal(support.A[:, 0], 1.0)
        np.testing.assert_array_equal(support.A[:, n_params:], X)

    def test_covariates_monotonicity_preserved(self):
        """nonneg_lower does not disturb the leading monotonicity block."""
        n_params = 3
        X = np.array([[0.7, -1.2], [0.1, 2.0], [-0.4, 0.5], [1.5, 0.3]])
        total = n_params + X.shape[1]
        cm = shift_rows(n_params, total_params=total, nonneg_lower=True, X=X).matrices
        np.testing.assert_array_equal(
            cm.A_ineq[: n_params - 1], _difference_matrix(n_params, total)
        )

    def test_combines_with_boundary_equality(self):
        """nonneg_lower (A_ineq rows) and lower= (C_eq row) can coexist.

        Covariates of one sign leave β free above, so nothing is forced."""
        n_params = 4
        X = np.array([[0.5], [0.3]])
        total = n_params + X.shape[1]
        cm = shift_rows(
            n_params, lower=0.0, total_params=total, nonneg_lower=True, X=X
        ).matrices
        assert cm.A_ineq.shape == (3 + 2, total)
        assert cm.C_eq.shape == (1, total)
        np.testing.assert_array_equal(cm.C_eq[0], [1.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(cm.d_eq, [0.0])

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (dict(total_params=5, X=np.array([1.0, 2.0, 3.0])), "X must be 2-D"),
            (dict(total_params=5, X=np.zeros((4, 3))), "columns"),
            (dict(total_params=5), "X must be provided"),
        ],
    )
    def test_invalid_design_raises(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            shift_rows(3, nonneg_lower=True, **kwargs)


# ---------------------------------------------------------------------------
# Fixed coefficients: rows that touch only them (issue #232, ADR 0010)
# ---------------------------------------------------------------------------


def _scaled_design() -> dict[str, np.ndarray]:
    """Shift + scale exponential design; row 1 is a baseline (x_d = x_s = 0),
    row 2 has x_d = 0 only."""
    return {
        "X": np.array([[0.5], [0.0], [0.0], [-1.0]]),
        "X_scale": np.array([[1.0], [0.0], [2.0], [0.5]]),
        "offset": np.array([0.1, 0.2, 0.3, 0.4]),
    }


class TestFixedRows:
    """A fit validates, then drops, rows that touch only fixed coefficients:
    on ``{θ_F = c_F}`` such a row is a constant, so dropping a satisfied one
    leaves the feasible set unchanged."""

    @pytest.mark.parametrize("fixed", [None, {}, {2: 2.3}, {0: -0.5, 3: 2.0}])
    def test_without_constant_rows_nothing_changes(self, fixed):
        X = np.array([[1.0], [-2.0]])
        kwargs = dict(total_params=5, nonneg_lower=True, X=X, offset=np.ones(2))
        plain = shift_rows(4, **kwargs).matrices
        rows = shift_rows(4, fixed_params=fixed, **kwargs)
        assert rows.forced == {}
        for name in ("A_ineq", "b_ineq"):
            np.testing.assert_array_equal(
                getattr(rows.matrices, name), getattr(plain, name)
            )
        np.testing.assert_array_equal(
            rows.matrices.C_eq, np.eye(5)[list(fixed or {})].reshape(-1, 5)
        )

    def test_equal_neighbours_drop_their_monotonicity_row(self):
        cm = shift_rows(5, fixed_params={2: 2.3, 3: 2.3}).matrices
        D = MonotonicityConstraint(5).as_matrix()
        np.testing.assert_array_equal(cm.A_ineq, D[[0, 1, 3]])
        np.testing.assert_array_equal(cm.b_ineq, np.zeros(3))

    def test_unequal_neighbours_drop_their_row_too(self):
        """A satisfied constant row is dropped whatever its slack."""
        cm = shift_rows(5, fixed_params={2: 2.3, 3: 2.5}).matrices
        assert cm.A_ineq.shape == (3, 5)

    def test_lower_counts_as_fixed(self):
        """``lower`` fixes θ0, so the row θ1 − θ0 is constant; ``lower``
        stays a boundary row, ahead of the pin row."""
        cm = shift_rows(4, lower=-1.0, fixed_params={1: -1.0}).matrices
        np.testing.assert_array_equal(
            cm.A_ineq, MonotonicityConstraint(4).as_matrix()[1:]
        )
        np.testing.assert_array_equal(cm.C_eq, np.eye(4)[[0, 1]])
        np.testing.assert_array_equal(cm.d_eq, [-1.0, -1.0])

    def test_every_basis_coefficient_fixed_leaves_no_rows(self):
        cm = shift_rows(3, fixed_params={0: 1.0, 1: 1.0, 2: 2.0}).matrices
        assert cm.A_ineq.shape == (0, 3)
        assert cm.b_ineq.shape == (0,)

    def test_single_support_row_on_fixed_theta0_is_dropped(self):
        cm = shift_rows(
            4, nonneg_lower=True, offset=np.array([-0.5, 0.25]), fixed_params={0: 0.5}
        ).matrices
        np.testing.assert_array_equal(cm.A_ineq, MonotonicityConstraint(4).as_matrix())

    def test_only_zero_covariate_support_rows_are_constant(self):
        X = np.array([[1.0], [0.0], [2.0]])
        cm = shift_rows(
            3, total_params=4, nonneg_lower=True, X=X, fixed_params={0: 0.5}
        ).matrices
        # Monotonicity, then the support rows of observations 0 and 2.
        np.testing.assert_array_equal(
            cm.A_ineq[2:], [[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0]]
        )

    def test_fixed_beta_makes_every_support_row_constant(self):
        X = np.array([[1.0], [0.0], [2.0]])
        cm = shift_rows(
            3, total_params=4, nonneg_lower=True, X=X, fixed_params={0: 0.5, 3: 0.1}
        ).matrices
        np.testing.assert_array_equal(cm.A_ineq, _difference_matrix(3, 4))

    def test_scaled_baseline_row_leaves_the_nonlinear_block(self):
        d = _scaled_design()
        rows = shift_rows(
            3, total_params=5, nonneg_lower=True, fixed_params={0: 0.5}, **d
        )
        g = rows.matrices.nonlinear_ineq
        assert g is not None and g.n_rows == 3
        np.testing.assert_array_equal(g.X, d["X"][[0, 2, 3]])
        np.testing.assert_array_equal(g.X_scale, d["X_scale"][[0, 2, 3]])
        np.testing.assert_array_equal(g.offset, d["offset"][[0, 2, 3]])

    def test_scaled_rows_are_constant_in_gamma_when_theta0_is_zero(self):
        """``c_0 = 0`` removes γ from ``g_i``: row 2 (x_d = 0, x_s ≠ 0)
        is constant too."""
        d = _scaled_design()
        rows = shift_rows(
            3, total_params=5, nonneg_lower=True, fixed_params={0: 0.0}, **d
        )
        g = rows.matrices.nonlinear_ineq
        assert g is not None
        np.testing.assert_array_equal(g.X, d["X"][[0, 3]])

    def test_scaled_block_with_every_row_constant_is_none(self):
        rows = shift_rows(
            3,
            total_params=5,
            nonneg_lower=True,
            fixed_params={0: 0.5, 3: 0.0, 4: 0.0},
            **_scaled_design(),
        )
        assert rows.matrices.nonlinear_ineq is None

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_scipy_forms_drop_the_same_rows(self, solver):
        """The pin rows are removed with their coefficients, and ``lower``
        on a pin row's coefficient is no second row (#296)."""
        X = np.array([[1.0], [0.0], [2.0]])
        rows = shift_rows(
            4,
            lower=0.5,
            total_params=5,
            nonneg_lower=True,
            X=X,
            fixed_params={0: 0.5, 1: 0.5},
        )
        cons = rows.scipy(solver)
        assert len(cons) == 2
        if solver == "slsqp":
            theta = np.array([0.5, 0.5, 1.0, 2.0, 0.1])
            np.testing.assert_allclose(cons[0]["fun"](theta), [0.5, 1.0])
            np.testing.assert_allclose(cons[1]["fun"](theta), [0.6, 0.7])
        else:
            assert cons[0].A.shape == (2, 5)
            assert cons[1].A.shape == (2, 5)

    def test_scipy_forms_omit_an_emptied_block(self):
        rows = shift_rows(2, nonneg_lower=True, fixed_params={0: 0.0, 1: 0.0})
        assert rows.scipy("trust-constr") == []

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (
                dict(nonneg_lower=True, fixed_params={0: -0.5}),
                r"exponential support row 0 \(1\.0\*theta\[0\] >= 0\.0\).*"
                r"expected at least 0\.0, got -0\.5",
            ),
            (
                dict(fixed_params={1: 2.0, 2: 1.0}),
                r"monotonicity row 1 \(-1\.0\*theta\[1\] \+ 1\.0\*theta\[2\] "
                r">= 0\.0\).*expected at least 0\.0, got -1\.0",
            ),
            (
                dict(
                    total_params=4,
                    nonneg_lower=True,
                    X=np.array([[1.0], [0.0]]),
                    offset=np.array([0.0, -0.75]),
                    fixed_params={0: 0.5},
                ),
                r"exponential support row 1 .*expected at least 0\.75, got 0\.5",
            ),
        ],
    )
    def test_violated_constant_row_raises(self, kwargs, match):
        with pytest.raises(ConstantRowError, match=match) as info:
            shift_rows(3, **kwargs)
        assert isinstance(info.value, ValueError)
        assert "lower, upper and fixed_params" in str(info.value)

    def test_violated_constant_nonlinear_row_raises(self):
        d = {**_scaled_design(), "offset": np.array([0.1, -0.75, 0.3, 0.4])}
        with pytest.raises(ConstantRowError, match=r"support row 1 .*got -0\.25"):
            shift_rows(3, total_params=5, nonneg_lower=True, fixed_params={0: 0.5}, **d)

    def test_fixed_only_rows(self):
        A = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(
            fixed_only_rows(A, {1: 0.0, 2: 0.0}), [False, True, True]
        )
        np.testing.assert_array_equal(fixed_only_rows(A, {}), [False, False, True])


# ---------------------------------------------------------------------------
# Forced coefficients: constant rows of forced coefficients (issue #262,
# ADR 0010 Decision 10)
# ---------------------------------------------------------------------------
# A fit derives its forced set from the range LPs (FitRows.forced); these
# tests set it directly on the row parts FitRows reduces.


def _reduced(
    n_params: int,
    *,
    fixed: dict[int, float],
    forced: tuple[int, ...] = (),
    total_params: int | None = None,
    **design: Any,
) -> ConstraintMatrices:
    """The fit's row parts, reduced on ``fixed`` with ``forced`` given."""
    total = n_params if total_params is None else total_params
    if "X_scale" in design:
        design["q_s"] = design["X_scale"].shape[1]
    parts = _constraint_parts(n_params, total, nonneg_lower=True, **design)
    return parts.reduced(fixed, forced=forced).matrices()


def _forced_beta_kwargs(beta: float) -> dict[str, Any]:
    """θ0 = 0 with rows θ0 + β ≥ 1 and θ0 − β ≥ −1, which force β = 1;
    ``beta`` is the value β is pinned to."""
    return dict(
        total_params=4,
        X=np.array([[1.0], [-1.0]]),
        offset=np.array([-1.0, 1.0]),
        fixed={0: 0.0, 3: beta},
    )


class TestForcedRows:
    """A row made constant by a forced coefficient holds up to the gate's
    normalised feasibility tolerance 1e-8; every other constant row is
    checked exactly."""

    @pytest.mark.parametrize("beta", [1.0, 1.0 - 1e-12, 1.0 + 1e-12, 1.0 - 5e-9])
    def test_forced_row_within_tolerance_is_dropped(self, beta):
        cm = _reduced(3, forced=(3,), **_forced_beta_kwargs(beta))
        np.testing.assert_array_equal(cm.A_ineq, _difference_matrix(3, 4))

    @pytest.mark.parametrize("beta", [1.0 - 1e-12, 1.0 + 1e-12])
    def test_without_forced_the_check_is_exact(self, beta):
        with pytest.raises(ConstantRowError, match="exponential support row"):
            _reduced(3, **_forced_beta_kwargs(beta))

    @pytest.mark.parametrize("beta", [1.0 - 1e-7, 1.0 + 1e-7])
    def test_forced_row_beyond_tolerance_raises(self, beta):
        """The normalisation is max(1, |b|, ‖a‖₁) = 2 for these rows."""
        with pytest.raises(ConstantRowError, match="exponential support row"):
            _reduced(3, forced=(3,), **_forced_beta_kwargs(beta))

    def test_tolerance_is_normalised(self):
        """Row θ0 + 10·β ≥ 10 with θ0 = 0: a violation of 1e-7 is 1e-7/11
        normalised, inside the tolerance."""
        kwargs: dict[str, Any] = dict(
            total_params=4,
            X=np.array([[10.0]]),
            offset=np.array([-10.0]),
            fixed={0: 0.0, 3: 1.0 - 1e-8},
        )
        cm = _reduced(3, forced=(3,), **kwargs)
        assert cm.A_ineq.shape == (2, 4)
        with pytest.raises(ConstantRowError):
            _reduced(3, **kwargs)

    def test_rows_without_a_forced_coefficient_stay_exact(self):
        """θ1 forced does not relax the support row on θ0 alone."""
        with pytest.raises(ConstantRowError, match="exponential support row 0"):
            _reduced(3, fixed={0: -1e-12, 1: 0.0}, forced=(1,))

    def test_fit_rows_pass_their_forced_set(self):
        """``FitRows`` reduces with the β its range LP forces: the support
        rows it makes constant are dropped, not raised on (#262)."""
        rows = shift_rows(
            3,
            total_params=4,
            nonneg_lower=True,
            X=np.array([[1.0], [-1.0]]),
            offset=np.array([-1.0, 1.0]),
            fixed_params={0: 0.0},
        )
        assert rows.forced.keys() == {3}
        np.testing.assert_allclose(rows.forced[3], 1.0, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(rows.matrices.A_ineq, _difference_matrix(3, 4))


def _forced_scaled_kwargs(beta: float, gamma: float) -> dict[str, Any]:
    """Scaled rows −0.2·exp(±0.5·γ) ± β + 0.2 ≥ 0 with θ0 = −0.2, which
    force β = γ = 0 (ADR 0010 Decision 12); ``beta`` and ``gamma`` are the
    values they are pinned to."""
    return dict(
        total_params=5,
        X=np.array([[1.0], [-1.0]]),
        offset=np.full(2, 0.2),
        X_scale=np.array([[1.0], [-1.0]]),
        fixed={0: -0.2, 3: beta, 4: gamma},
    )


class TestForcedScaledRows:
    """A scaled support row made constant by a forced coefficient holds up
    to the gate's tolerance, normalised by max(1, |offsetᵢ|, ‖∇gᵢ‖₁)
    (issue #272); without ``forced`` the check stays exact."""

    @pytest.mark.parametrize(
        ("beta", "gamma", "forced"),
        [
            (1e-12, 0.0, (3,)),
            (-1e-12, 0.0, (3,)),
            (0.0, 1e-12, (4,)),
            (0.0, -1e-12, (4,)),
            # θ0 forced: every row has a non-zero on it.
            (1e-12, 0.0, (0,)),
        ],
    )
    def test_forced_row_within_tolerance_is_dropped(self, beta, gamma, forced):
        kwargs = _forced_scaled_kwargs(beta, gamma)
        with pytest.raises(ConstantRowError, match="exponential support row"):
            _reduced(3, **kwargs)
        assert _reduced(3, forced=forced, **kwargs).nonlinear_ineq is None

    @pytest.mark.parametrize("beta", [1e-7, -1e-7])
    def test_forced_row_beyond_tolerance_raises(self, beta):
        """‖∇gᵢ‖₁ = 1 + 1 + 0.1 = 2.1: a violation of 1e-7 is 4.8e-8."""
        with pytest.raises(ConstantRowError, match="exponential support row"):
            _reduced(3, forced=(3,), **_forced_scaled_kwargs(beta, 0.0))

    def test_gamma_forced_does_not_relax_rows_without_x_s(self):
        """A row with x_s,i = 0 has no non-zero on γ; it stays exact."""
        kwargs = _forced_scaled_kwargs(0.0, 0.0)
        kwargs.update(
            X_scale=np.array([[1.0], [0.0]]), fixed={0: -0.2 - 1e-12, 3: 0.0, 4: 0.0}
        )
        with pytest.raises(ConstantRowError, match="exponential support row 1"):
            _reduced(3, forced=(4,), **kwargs)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


@given(
    n_params=st.integers(2, 10),
    seed=st.integers(0, 2**31 - 1),
)
@settings(max_examples=300)
def test_monotone_property_ascending(n_params, seed):
    """D @ theta >= 0 for any non-decreasing theta."""
    rng = np.random.default_rng(seed)
    theta = np.sort(rng.uniform(-100, 100, size=n_params))
    D = MonotonicityConstraint(n_params).as_matrix()
    assert np.all(D @ theta >= -1e-12)


@given(
    n_params=st.integers(2, 10),
    seed=st.integers(0, 2**31 - 1),
)
@settings(max_examples=300)
def test_monotone_property_strictly_descending(n_params, seed):
    """D @ theta < 0 for any strictly decreasing theta."""
    rng = np.random.default_rng(seed)
    increments = rng.uniform(0.01, 1.0, size=n_params)
    theta = np.cumsum(increments)[::-1]  # strictly decreasing
    D = MonotonicityConstraint(n_params).as_matrix()
    assert np.all(D @ theta < 0)
