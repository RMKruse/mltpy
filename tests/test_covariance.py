"""The covariance rules of ``mltpy._covariance`` on plain matrices (#322).

ADR 0014: a matrix is singular when R's ``solve()`` refuses it; the
active-set form borders ``H`` on the binding rows and is evaluated as
``F Fᵀ``; R ``mlt::vcov.mlt``'s ridge ``H + λ·I`` (λ = 1e-6, else 2e-6) comes
with R's warning text; a strictly negative diagonal entry marks the matrix
refused. ADR 0010: fixed coefficients get exactly zero rows and columns, and
every mode runs on the free block. The model's policy (warnings, refusal
messages, the profile seed) is tested in ``tests/test_vcov.py``.

R references: the "Singular Hessian" and "fixed_coef" blocks of
``reference/generate_reference.R`` (R 4.6.1, mlt 1.8.4).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from mltpy._covariance import (
    ACTIVE_MULTIPLIER_TOL,
    MACHINE_EPS,
    Covariance,
    binding_rows,
    bordered_covariance,
    covariance,
    solve_rcond,
)

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"
R_RIDGE_WARNING = "Hessian is not invertible, an approximation is used"
MODES = ("active", "auglag", None)


def _ref(name: str) -> np.ndarray:
    path = REF_DIR / f"{name}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} missing; run reference/generate_reference.R")
    return np.loadtxt(path, dtype=np.float64)


def _cov(
    H: np.ndarray,
    regularize: str | None = "active",
    *,
    A: np.ndarray | None = None,
    mu: np.ndarray | None = None,
    fixed: list[int] | None = None,
    W: float = 1.0,
) -> Covariance:
    return covariance(
        H,
        A_ineq=A,
        mu_ineq=mu,
        fixed=fixed,
        total_weight=W,
        regularize=regularize,
    )


def _spd(n: int, seed: int, scale: float = 1.0) -> np.ndarray:
    """A symmetric positive definite ``(n, n)`` matrix."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return scale * (Q * rng.uniform(0.5, 5.0, n)) @ Q.T


def _differences(n_basis: int, n: int) -> np.ndarray:
    """Monotonicity rows ``θ_{i+1} − θ_i ≥ 0`` on the first ``n_basis`` of
    ``n`` coordinates."""
    A = np.zeros((n_basis - 1, n))
    for i in range(n_basis - 1):
        A[i, i] = -1.0
        A[i, i + 1] = 1.0
    return A


def _bordered_inverse(H: np.ndarray, A: np.ndarray) -> np.ndarray:
    """The top-left block of ``inv([[H, Aᵀ], [A, 0]])``, evaluated directly."""
    n, m = H.shape[0], A.shape[0]
    K = np.zeros((n + m, n + m))
    K[:n, :n] = H
    K[:n, n:] = A.T
    K[n:, :n] = A
    return np.linalg.inv(K)[:n, :n]


def _embed(V_ff: np.ndarray, free: np.ndarray, n: int) -> np.ndarray:
    V = np.zeros((n, n))
    V[np.ix_(free, free)] = V_ff
    return V


# ---------------------------------------------------------------------------
# R's solve() test
# ---------------------------------------------------------------------------


class TestSolveRcond:
    def test_agrees_with_R_on_the_laplace_hessian(self) -> None:
        """R's solve() refuses the Laplace exact-data Hessian; so does this
        test, although np.linalg.inv returns without error."""
        H = _ref("vcov_laplace_hessian")
        assert float(_ref("vcov_laplace_rcond")) < MACHINE_EPS
        assert solve_rcond(H) < MACHINE_EPS
        np.linalg.inv(H)  # does not raise: an exact-pivot test misses it

    def test_accepts_a_regular_matrix(self) -> None:
        assert solve_rcond(np.array([[2.0, 0.5], [0.5, 1.0]])) > MACHINE_EPS

    @pytest.mark.parametrize(
        ("A", "expected"),
        [
            pytest.param(np.zeros((2, 2)), 0.0, id="exact-zero-pivot"),
            pytest.param(np.array([[1.0, np.nan], [0.0, 1.0]]), 0.0, id="nan"),
            pytest.param(np.diag([1.0, np.inf]), 0.0, id="inf"),
            pytest.param(np.zeros((0, 0)), 1.0, id="empty"),
            pytest.param(np.eye(3), 1.0, id="identity"),
        ],
    )
    def test_edge_cases(self, A: np.ndarray, expected: float) -> None:
        assert solve_rcond(A) == expected

    @pytest.mark.parametrize("scale", [1e-200, 1e-8, 1.0, 1e8, 1e200])
    def test_scale_invariant(self, scale: float) -> None:
        """A reciprocal condition number does not depend on the scale."""
        H = _spd(5, seed=4)
        np.testing.assert_allclose(solve_rcond(scale * H), solve_rcond(H), rtol=1e-12)


# ---------------------------------------------------------------------------
# The binding-row rule
# ---------------------------------------------------------------------------


class TestBindingRows:
    def test_threshold_is_per_unit_weight(self) -> None:
        """``mu / W > 1e-8``: the same multiplier binds at a small total
        weight and not at a large one."""
        A = _differences(4, 4)
        mu = np.array([0.0, 5e-7, 2.0])
        np.testing.assert_array_equal(binding_rows(A, mu, 10.0), A[1:])
        np.testing.assert_array_equal(binding_rows(A, mu, 1e3), A[2:])

    def test_threshold_is_strict(self) -> None:
        A = _differences(3, 3)
        mu = np.array([ACTIVE_MULTIPLIER_TOL * 4.0, 1.0])
        np.testing.assert_array_equal(binding_rows(A, mu, 4.0), A[1:])

    def test_all_zero_row_is_dropped(self) -> None:
        """A binding row left with no non-zero entry (on the free columns)
        constrains nothing and is not a binding row."""
        A = np.array([[1.0, 0.0], [0.0, 0.0], [-1.0, 1.0]])
        np.testing.assert_array_equal(binding_rows(A, np.ones(3), 1.0), A[[0, 2]])

    def test_none_binding_keeps_the_column_count(self) -> None:
        rows = binding_rows(_differences(4, 6), np.zeros(3), 1.0)
        assert rows.shape == (0, 6)

    def test_empty_rows(self) -> None:
        rows = binding_rows(np.zeros((0, 3)), np.zeros(0), 1.0)
        assert rows.shape == (0, 3)

    @pytest.mark.parametrize("W", [0.0, -1.0, np.nan])
    def test_total_weight_must_be_positive(self, W: float) -> None:
        with pytest.raises(ValueError, match="total_weight"):
            binding_rows(_differences(3, 3), np.ones(2), W)

    def test_one_multiplier_per_row(self) -> None:
        with pytest.raises(ValueError, match="mu_ineq"):
            binding_rows(_differences(3, 3), np.ones(3), 1.0)

    def test_nan_multiplier_does_not_bind(self) -> None:
        """``nan / W > tol`` is False, as in the comparison it replaces."""
        A = _differences(3, 3)
        np.testing.assert_array_equal(
            binding_rows(A, np.array([np.nan, 1.0]), 1.0), A[1:]
        )


# ---------------------------------------------------------------------------
# The bordered active-set form in factored evaluation (ADR 0014, #252 / #254)
# ---------------------------------------------------------------------------
#
# Where K = [[H, A_aᵀ], [A_a, 0]] passes R's solve() test, its top-left inverse
# block is V = Z (ZᵀHZ)⁻¹ Zᵀ (Z an orthonormal null-space basis of A_a).  With
# ZᵀHZ positive definite it is evaluated as F Fᵀ, so a variance that is
# exactly zero cannot round negative; an indefinite ZᵀHZ keeps inv(K)[:n, :n].


def _bordered_or_fail(H: np.ndarray, A: np.ndarray) -> np.ndarray:
    V = bordered_covariance(H, A)
    assert V is not None
    return V


class TestBorderedCovariance:
    """``bordered_covariance`` against the bordered inverse it evaluates."""

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
    @pytest.mark.parametrize(("n", "m"), [(2, 1), (4, 1), (6, 3), (8, 5), (9, 8)])
    def test_identity_on_positive_definite_reduced_hessian(
        self, n: int, m: int, scale: float
    ) -> None:
        H = _spd(n, seed=10 * n + m, scale=scale)
        A = np.random.default_rng(10 * n + m + 1).normal(size=(m, n))
        V = _bordered_or_fail(H, A)
        expected = _bordered_inverse(H, A)
        np.testing.assert_allclose(
            V, expected, rtol=1e-12, atol=1e-13 * np.abs(expected).max()
        )
        assert np.all(np.diag(V) >= 0.0)
        np.testing.assert_array_equal(V, V.T)

    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
    def test_singular_hessian_held_by_its_row(self, scale: float) -> None:
        """``H`` flat along θ₀, which a single row holds (the exponential
        support row): ``K`` passes, θ₀'s variance is exactly zero."""
        rng = np.random.default_rng(3)
        B = rng.normal(size=(4, 4))
        H = np.zeros((5, 5))
        H[1:, 1:] = scale * (B @ B.T + 4.0 * np.eye(4))
        A = np.eye(5)[[0]]
        V = _bordered_or_fail(H, A)
        expected = _bordered_inverse(H, A)
        np.testing.assert_allclose(
            V, expected, rtol=1e-12, atol=1e-13 * np.abs(expected).max()
        )
        assert np.all(V[0] == 0.0) and np.all(V[:, 0] == 0.0)
        np.testing.assert_allclose(V[1:, 1:], np.linalg.inv(H[1:, 1:]), rtol=1e-12)

    def test_rows_holding_every_coordinate_give_zero(self) -> None:
        """``m = n`` independent rows leave no free direction: ``V = 0``."""
        H = _spd(4, seed=7)
        A = np.random.default_rng(8).normal(size=(4, 4))
        V = _bordered_or_fail(H, A)
        np.testing.assert_array_equal(V, np.zeros((4, 4)))
        np.testing.assert_allclose(_bordered_inverse(H, A), V, atol=1e-14)

    def test_indefinite_reduced_hessian_is_bitwise_inverse(self) -> None:
        """``K`` non-singular, ``ZᵀHZ`` indefinite: ``inv(K)[:n, :n]``, bitwise,
        with the negative variance that ADR 0014's Decision 8 refuses."""
        H = np.diag([1.0, -1.0, 2.0])
        H[0, 2] = H[2, 0] = 0.3
        A = np.array([[1.0, 0.5, 0.0]])
        V = _bordered_or_fail(H, A)
        np.testing.assert_array_equal(V, _bordered_inverse(H, A))
        assert np.min(np.diag(V)) < 0.0

    def test_dependent_rows_are_refused(self) -> None:
        """A ``K`` that R's ``solve()`` refuses gives ``None`` (R's ridge)."""
        H = _spd(4, seed=2)
        A = np.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
        assert bordered_covariance(H, A) is None

    def test_zero_hessian_is_tested_unscaled(self) -> None:
        """``‖H‖₁ = 0`` leaves ``K`` unscaled; one row cannot hold two
        flat coordinates, so ``K`` is singular."""
        assert bordered_covariance(np.zeros((2, 2)), np.array([[1.0, 0.0]])) is None


# ---------------------------------------------------------------------------
# covariance(): the inverse, the active-set form and the regularize modes
# ---------------------------------------------------------------------------


class TestInverse:
    @pytest.mark.parametrize("regularize", MODES)
    def test_regular_hessian_without_binding_rows_is_bare_inverse(
        self, regularize: str | None
    ) -> None:
        H = _spd(5, seed=1)
        out = _cov(H, regularize, A=_differences(5, 5), mu=np.zeros(4), W=50.0)
        np.testing.assert_array_equal(out.matrix, np.linalg.inv(H))
        assert out.form == "inverse"
        assert out.ridge_message is None
        assert not out.refused

    @pytest.mark.parametrize("regularize", MODES)
    def test_scipy_fits_have_no_binding_rows(self, regularize: str | None) -> None:
        """``A_ineq`` or ``mu_ineq`` missing: no row binds."""
        H = _spd(4, seed=2)
        for A, mu in ((None, None), (_differences(4, 4), None), (None, np.ones(3))):
            out = _cov(H, regularize, A=A, mu=mu)
            np.testing.assert_array_equal(out.matrix, np.linalg.inv(H))
            assert out.form == "inverse"

    def test_active_keeps_the_inverse_where_rows_bind(self) -> None:
        """``'active'`` borders only where ``solve()`` refuses ``H``."""
        H = _spd(4, seed=3)
        out = _cov(H, "active", A=_differences(4, 4), mu=np.array([0.0, 3.0, 0.0]))
        np.testing.assert_array_equal(out.matrix, np.linalg.inv(H))
        assert out.form == "inverse"

    def test_one_coefficient(self) -> None:
        out = _cov(np.array([[4.0]]))
        np.testing.assert_array_equal(out.matrix, [[0.25]])
        assert out.form == "inverse"

    def test_no_coefficient(self) -> None:
        out = _cov(np.zeros((0, 0)))
        assert out.matrix.shape == (0, 0)
        assert out.form == "inverse" and not out.refused

    @pytest.mark.parametrize("scale", [1e-6, 1e6])
    def test_weight_scale(self, scale: float) -> None:
        """Scaling ``H`` by ``c`` scales the inverse by ``1/c``."""
        H = _spd(4, seed=5)
        np.testing.assert_allclose(
            _cov(scale * H).matrix, _cov(H).matrix / scale, rtol=1e-12
        )


class TestActiveSet:
    @staticmethod
    def _flat_theta0(n: int = 5) -> np.ndarray:
        """A Hessian flat along θ₀ (θ₀ held by its row, as on the
        exponential support floor)."""
        H = np.zeros((n, n))
        H[1:, 1:] = _spd(n - 1, seed=11)
        return H

    @pytest.mark.parametrize("regularize", ["active", "auglag"])
    def test_singular_hessian_held_by_a_binding_row(self, regularize: str) -> None:
        H = self._flat_theta0()
        A = np.vstack([np.eye(5)[[0]], _differences(5, 5)])
        mu = np.array([40.0, 0.0, 0.0, 0.0, 0.0])
        out = _cov(H, regularize, A=A, mu=mu, W=40.0)
        assert out.form == "active_set"
        assert out.ridge_message is None and not out.refused
        np.testing.assert_array_equal(out.matrix, bordered_covariance(H, A[[0]]))
        assert np.all(out.matrix[0] == 0.0) and np.all(out.matrix[:, 0] == 0.0)
        assert np.all(np.isfinite(out.matrix)) and np.all(np.diag(out.matrix) >= 0)

    def test_auglag_borders_a_regular_hessian(self) -> None:
        """``'auglag'`` borders whenever a row binds: the projection
        ``H⁻¹ − H⁻¹Aᵀ(AH⁻¹Aᵀ)⁻¹AH⁻¹``, the ρ→∞ limit of
        ``(H + ρ·AᵀA)⁻¹``."""
        H = _spd(5, seed=6)
        A = _differences(5, 5)
        mu = np.array([0.0, 0.0, 0.0, 0.4])
        out = _cov(H, "auglag", A=A, mu=mu, W=150.0)
        assert out.form == "active_set"
        A_b = A[3:]
        H_inv = np.linalg.inv(H)
        expected = H_inv - H_inv @ A_b.T @ np.linalg.solve(
            A_b @ H_inv @ A_b.T, A_b @ H_inv
        )
        np.testing.assert_allclose(out.matrix, expected, atol=1e-12)
        assert not np.allclose(out.matrix, H_inv)

    def test_multiplier_below_the_threshold_does_not_border(self) -> None:
        H = _spd(5, seed=6)
        mu = np.array([0.0, 0.0, 0.0, 0.4])
        out = _cov(H, "auglag", A=_differences(5, 5), mu=mu, W=1e8)
        np.testing.assert_array_equal(out.matrix, np.linalg.inv(H))
        assert out.form == "inverse"


class TestRegularizeNone:
    def test_raises_on_a_singular_hessian(self) -> None:
        H = TestActiveSet._flat_theta0()
        A = np.eye(5)[[0]]
        with pytest.raises(RuntimeError, match=r"singular.*reciprocal condition"):
            _cov(H, None, A=A, mu=np.ones(1))

    def test_raises_on_a_computationally_singular_hessian(self) -> None:
        """R's test, not an exactly zero pivot: the Laplace Hessian."""
        with pytest.raises(RuntimeError, match="singular") as excinfo:
            _cov(_ref("vcov_laplace_hessian"), None)
        text = str(excinfo.value)
        assert text.startswith("vcov() could not be computed")
        assert "Pass regularize='active'" in text

    def test_raises_on_a_nonfinite_hessian(self) -> None:
        with pytest.raises(RuntimeError, match="singular"):
            _cov(np.diag([1.0, np.nan]), None)


# ---------------------------------------------------------------------------
# R's ridge (ADR 0014, Decision 2)
# ---------------------------------------------------------------------------


class TestRidge:
    @pytest.mark.parametrize("regularize", ["active", "auglag"])
    def test_laplace_hessian_matches_R(self, regularize: str) -> None:
        """R's vcov.mlt on R's Laplace Hessian: solve(H + 1e-6·I)."""
        out = _cov(_ref("vcov_laplace_hessian"), regularize)
        assert out.form == "ridge" and not out.refused
        np.testing.assert_allclose(
            out.matrix, _ref("vcov_laplace_vcov"), rtol=1e-6, atol=1e-10
        )
        assert out.ridge_message is not None
        assert out.ridge_message.startswith(R_RIDGE_WARNING)
        assert "inv(H + 1e-06·I)" in out.ridge_message

    def test_step_three_matches_R(self) -> None:
        """H + 1e-6·I is still singular, H + 2e-6·I is not: R's third step."""
        out = _cov(np.diag([1.0, -1e-6, 0.0]))
        assert out.form == "ridge"
        np.testing.assert_allclose(
            out.matrix, _ref("vcov_laplace_step3_vcov"), rtol=1e-6, atol=1e-10
        )
        assert out.ridge_message is not None
        assert "inv(H + 2e-06·I)" in out.ridge_message

    def test_binding_rows_that_leave_the_flat_direction_give_the_ridge(
        self,
    ) -> None:
        """Difference rows are orthogonal to a flat shift of every
        coordinate, so the bordered matrix is singular too (Laplace)."""
        H = np.array(
            [[1.0, -1.0, 0.0, 0.0], [-1.0, 2.0, -1.0, 0.0], [0.0, -1.0, 2.0, -1.0]]
            + [[0.0, 0.0, -1.0, 1.0]]
        )  # a path Laplacian: flat along (1, 1, 1, 1)
        assert solve_rcond(H) < MACHINE_EPS
        out = _cov(H, "auglag", A=_differences(4, 4), mu=np.ones(3))
        assert out.form == "ridge"

    @pytest.mark.parametrize("regularize", ["active", "auglag"])
    @pytest.mark.parametrize(
        "H",
        [
            pytest.param(np.diag([1e20, 0.0]), id="refused-at-every-step"),
            pytest.param(np.diag([1.0, np.inf]), id="nonfinite"),
        ],
    )
    def test_failure_raises(self, regularize: str, H: np.ndarray) -> None:
        """Singular at every step, as R's ``stop("Hessian is not invertible")``."""
        with pytest.raises(RuntimeError, match="not invertible") as excinfo:
            _cov(H, regularize)
        assert "Expected a Hessian that is invertible after a small ridge" in str(
            excinfo.value
        )

    def test_ridged_matrix_can_be_refused(self) -> None:
        """The ridge does not hide an indefinite Hessian."""
        out = _cov(np.diag([1.0, -1e-6, 0.0, -1.0]))
        assert out.form == "ridge" and out.refused
        assert out.matrix[3, 3] == pytest.approx(-1.0 / (1.0 - 2e-6), rel=1e-12)


# ---------------------------------------------------------------------------
# R's refusal flag (ADR 0014, Decision 8)
# ---------------------------------------------------------------------------


class TestRefused:
    @pytest.mark.parametrize("regularize", MODES)
    def test_negative_diagonal_entry(self, regularize: str | None) -> None:
        out = _cov(np.diag([2.0, -1.0, 3.0]), regularize)
        assert out.refused
        np.testing.assert_array_equal(np.diag(out.matrix), [0.5, -1.0, 1 / 3])

    def test_indefinite_with_non_negative_diagonal_passes(self) -> None:
        """No eigenvalue test, as in R."""
        H = np.array([[0.0, 1.0], [1.0, 0.0]])
        out = _cov(H)
        assert np.min(np.linalg.eigvalsh(out.matrix)) < 0.0
        assert np.all(np.diag(out.matrix) >= 0.0)
        assert not out.refused

    def test_active_set_with_negative_curvature(self) -> None:
        H = np.diag([1.0, -1.0, 2.0])
        H[0, 2] = H[2, 0] = 0.3
        out = _cov(H, "auglag", A=np.array([[1.0, 0.5, 0.0]]), mu=np.ones(1))
        assert out.form == "active_set" and out.refused

    def test_zero_rows_of_fixed_coefficients_pass(self) -> None:
        out = _cov(_spd(3, seed=1), fixed=[1])
        assert out.matrix[1, 1] == 0.0 and not out.refused


# ---------------------------------------------------------------------------
# Fixed coefficients (ADR 0010): V = P (Pᵀ H P)⁻¹ Pᵀ
# ---------------------------------------------------------------------------


class TestFixedCoefficients:
    @pytest.mark.parametrize("regularize", MODES)
    def test_embeds_the_free_block_inverse(self, regularize: str | None) -> None:
        H = _spd(5, seed=12)
        free = np.array([0, 2, 4])
        out = _cov(H, regularize, fixed=[3, 1])
        assert out.matrix.shape == (5, 5)
        expected = _embed(np.linalg.inv(H[np.ix_(free, free)]), free, 5)
        np.testing.assert_array_equal(out.matrix, expected)
        assert np.all(out.matrix[[1, 3]] == 0.0)
        assert np.all(out.matrix[:, [1, 3]] == 0.0)
        assert out.form == "inverse"

    def test_singularity_is_judged_on_the_free_block(self) -> None:
        """A Hessian singular only along a fixed coordinate is not refused."""
        H = _spd(5, seed=13)
        H[0, :] = 0.0
        H[:, 0] = 0.0
        free = np.arange(1, 5)
        out = _cov(H, None, fixed=[0])
        expected = _embed(np.linalg.inv(H[np.ix_(free, free)]), free, 5)
        np.testing.assert_array_equal(out.matrix, expected)

    def test_none_raises_when_the_free_block_is_singular(self) -> None:
        with pytest.raises(RuntimeError, match="singular"):
            _cov(np.diag([5.0, 1.0, 1.0, 0.0, 1.0]), None, fixed=[0])

    @pytest.mark.parametrize("regularize", ["active", "auglag"])
    def test_ridge_applies_to_the_free_block(self, regularize: str) -> None:
        """R's ridge acts on R's (free-only) Hessian: H_ff + 2e-6·I here, as
        on the Laplace step-3 matrix, with fixed rows left at zero."""
        H_ff = np.diag([1.0, -1e-6, 0.0, 1.0])
        free = np.arange(1, 5)
        H = np.zeros((5, 5))
        H[0, 0] = 7.0
        H[np.ix_(free, free)] = H_ff
        out = _cov(H, regularize, fixed=[0])
        assert out.form == "ridge" and out.ridge_message is not None
        expected = _embed(np.linalg.inv(H_ff + 2e-6 * np.eye(4)), free, 5)
        np.testing.assert_allclose(out.matrix, expected, rtol=1e-12, atol=0.0)

    def test_binding_rows_are_restricted_to_the_free_columns(self) -> None:
        """The free block borders on each binding row's free columns, which
        equals the full bordered inverse with the pins as equality rows."""
        H = _spd(5, seed=14)
        A = _differences(5, 5)
        mu = np.array([0.0, 2.0, 0.0, 0.0])
        free = np.array([0, 1, 2, 3])
        out = _cov(H, "auglag", A=A, mu=mu, fixed=[4], W=10.0)
        assert out.form == "active_set"
        A_f = A[[1]][:, free]
        expected = _embed(_bordered_inverse(H[np.ix_(free, free)], A_f), free, 5)
        np.testing.assert_allclose(out.matrix, expected, rtol=1e-12, atol=1e-15)
        B = np.vstack([A[[1]], np.eye(5)[[4]]])
        np.testing.assert_allclose(
            out.matrix, _bordered_inverse(H, B), rtol=1e-9, atol=1e-12
        )

    def test_binding_row_on_fixed_coefficients_only_is_dropped(self) -> None:
        """A binding row with no free entry constrains nothing once the pins
        hold: the covariance is the one without it."""
        H = _spd(5, seed=15)
        A = _differences(5, 5)
        mu = np.array([0.0, 2.0, 0.0, 0.0])
        fixed = [0]
        expected = _cov(H, "auglag", A=A, mu=mu, fixed=fixed)
        with_row = _cov(
            H,
            "auglag",
            A=np.vstack([A, np.eye(5)[:1]]),
            mu=np.r_[mu, 10.0],
            fixed=fixed,
        )
        np.testing.assert_array_equal(with_row.matrix, expected.matrix)
        assert with_row.form == expected.form == "active_set"

    def test_only_rows_on_fixed_coefficients_bind(self) -> None:
        """Every binding row dropped: no active-set form, R's ridge."""
        H = TestActiveSet._flat_theta0()
        H[0, 0] = 1.0
        H[1, :] = H[:, 1] = 0.0
        out = _cov(H, "active", A=np.eye(5)[[0]], mu=np.ones(1), fixed=[0])
        assert out.form == "ridge"
        assert np.all(out.matrix[0] == 0.0) and np.all(out.matrix[:, 0] == 0.0)

    @pytest.mark.parametrize("regularize", MODES)
    def test_every_coefficient_fixed(self, regularize: str | None) -> None:
        out = _cov(np.diag([0.0, -1.0]), regularize, fixed=[1, 0])
        assert out.form == "fixed"
        np.testing.assert_array_equal(out.matrix, np.zeros((2, 2)))
        assert out.ridge_message is None and not out.refused

    @pytest.mark.parametrize("fixed", [None, [], np.array([], dtype=np.intp)])
    def test_no_fixed_coefficient(self, fixed: object) -> None:
        H = _spd(3, seed=16)
        out = covariance(
            H,
            A_ineq=None,
            mu_ineq=None,
            fixed=fixed,  # type: ignore[arg-type]
            total_weight=1.0,
            regularize="active",
        )
        np.testing.assert_array_equal(out.matrix, np.linalg.inv(H))

    @pytest.mark.parametrize(
        ("design", "fixed"), [("lower", 0), ("upper", 4), ("interior", 2)]
    )
    def test_free_block_is_R_free_only_vcov(self, design: str, fixed: int) -> None:
        """R ``mlt(fixed =)``: its free-only Hessian and vcov. The fixed
        coordinate's own entries of ``H`` do not matter."""
        H_ff = _ref(f"fixed_coef_{design}_hessian")
        n = H_ff.shape[0] + 1
        free = np.array([j for j in range(n) if j != fixed])
        H = np.full((n, n), 123.0)
        H[np.ix_(free, free)] = H_ff
        for regularize in ("active", None):
            out = _cov(H, regularize, fixed=[fixed])
            np.testing.assert_allclose(
                out.matrix[np.ix_(free, free)],
                _ref(f"fixed_coef_{design}_vcov"),
                rtol=1e-6,
                atol=1e-10,
            )
            assert np.all(out.matrix[fixed] == 0.0)
            assert np.all(out.matrix[:, fixed] == 0.0)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("regularize", ["unknown", "ridge", ""])
    def test_regularize(self, regularize: str) -> None:
        with pytest.raises(ValueError, match=r"regularize must be 'active', 'auglag'"):
            _cov(np.eye(2), regularize)

    @pytest.mark.parametrize(
        "H", [np.eye(3)[:2], np.ones(3), np.ones((2, 2, 2))], ids=["2x3", "1d", "3d"]
    )
    def test_hessian_must_be_square(self, H: np.ndarray) -> None:
        with pytest.raises(ValueError, match=r"H must be a square"):
            _cov(H)

    def test_rows_need_the_hessian_column_count(self) -> None:
        with pytest.raises(ValueError, match=r"A_ineq must have 3 columns"):
            _cov(np.eye(3), A=np.ones((2, 4)), mu=np.ones(2))

    def test_rows_must_be_two_dimensional(self) -> None:
        with pytest.raises(ValueError, match="A_ineq"):
            _cov(np.eye(3), A=np.ones(3), mu=np.ones(1))

    def test_one_multiplier_per_row(self) -> None:
        with pytest.raises(ValueError, match=r"mu_ineq must have one entry per row"):
            _cov(np.eye(3), A=_differences(3, 3), mu=np.ones(3))

    def test_multipliers_must_be_one_dimensional(self) -> None:
        with pytest.raises(ValueError, match="mu_ineq"):
            _cov(np.eye(3), A=_differences(3, 3), mu=np.ones((2, 1)))

    @pytest.mark.parametrize(
        ("fixed", "match"),
        [
            ([0, 0], "unique"),
            ([3], r"in \[0, 3\)"),
            ([-1], r"in \[0, 3\)"),
            ([0.5], "integer"),
            ([True], "integer"),
            ([[0]], "one-dimensional"),
        ],
    )
    def test_fixed(self, fixed: list[object], match: str) -> None:
        with pytest.raises(ValueError, match="fixed") as excinfo:
            _cov(np.eye(3), fixed=fixed)  # type: ignore[arg-type]
        assert excinfo.match(match)

    @pytest.mark.parametrize("W", [0.0, -2.0, np.nan])
    def test_total_weight_with_multipliers(self, W: float) -> None:
        with pytest.raises(ValueError, match=r"total_weight must be positive"):
            _cov(np.eye(3), A=_differences(3, 3), mu=np.ones(2), W=W)

    def test_total_weight_without_multipliers_is_not_used(self) -> None:
        out = _cov(np.eye(3), A=_differences(3, 3), mu=None, W=0.0)
        np.testing.assert_array_equal(out.matrix, np.eye(3))

    def test_nonfinite_hessian_takes_the_ridge_path(self) -> None:
        """No new rejection: rcond 0, then R's ridge, which fails here."""
        with pytest.raises(RuntimeError, match="not invertible"):
            _cov(np.diag([1.0, np.nan]))

    def test_result_is_frozen(self) -> None:
        out = _cov(np.eye(2))
        with pytest.raises(AttributeError):
            out.form = "ridge"  # type: ignore[misc]
