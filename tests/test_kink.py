"""Tests for mltpy._kink: the Laplace kink candidates of the kink-aware polish.

ADR 0008, amendment of 2026-12-08, Decisions 1–3: the candidates are the
movable, positive-weight exact rows, and ``h``, ``∂h/∂θ`` and ``Σ v_i ∇²h_i``
are checked against the closed form and complex-step derivatives.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from mltpy._kink import LaplaceKinkRows, laplace_kink_rows
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.variables import CensoredData

Vec = NDArray[np.float64]


@pytest.fixture
def design() -> dict[str, Vec]:
    rng = np.random.default_rng(7)
    n = 12
    return {
        "y": np.sort(rng.uniform(0.1, 0.9, n)),
        "X": rng.normal(size=(n, 2)),
        "S": rng.normal(size=(n, 1)),
        "offset": rng.normal(scale=0.1, size=n),
        "w": np.full(n, 1.0 / n),
    }


def _closed_form_h(
    theta: Vec, B: Vec, X: Vec, offset: Vec, S: Vec | None = None
) -> Vec:
    """h_i = (B_i θ_b) exp(0.5 s_i γ) + x_i β + offset_i, row by row."""
    p, q = B.shape[1], X.shape[1]
    out = np.empty(len(B))
    for i in range(len(B)):
        factor = 1.0 if S is None else np.exp(0.5 * float(S[i] @ theta[p + q :]))
        shift = float(X[i] @ theta[p : p + q])
        out[i] = float(B[i] @ theta[:p]) * factor + shift + offset[i]
    return out


def _complex_step_jacobian(kink: LaplaceKinkRows, theta: Vec) -> Vec:
    """∂h/∂θ by complex step, column by column (h is analytic in θ)."""
    p, q = kink.B.shape[1], kink.X.shape[1]
    cols = []
    for j in range(theta.size):
        t = theta.astype(np.complex128)
        t[j] += 1e-30j
        h0 = kink.B @ t[:p]
        f = np.ones_like(h0) if kink.S is None else np.exp(0.5 * (kink.S @ t[p + q :]))
        h = h0 * f + kink.X @ t[p : p + q] + kink.offset
        cols.append(h.imag / 1e-30)
    return np.column_stack(cols)


def test_shift_rows_match_the_closed_form(design: dict[str, Vec]) -> None:
    basis = BernsteinBasis(3, (0.0, 1.0))
    theta = np.array([-1.0, -0.2, 0.4, 1.1, 0.3, -0.5])
    kink = laplace_kink_rows(
        basis, design["y"], design["X"], design["w"], design["offset"], None, {}
    )
    assert kink is not None
    assert not kink.curved
    h, J = kink(theta)
    expected = _closed_form_h(
        theta, basis.evaluate(design["y"]), design["X"], design["offset"]
    )
    assert_allclose(h, expected, rtol=1e-14, atol=1e-15)
    assert kink.n_params == 6 and kink.free.all()
    assert_allclose(J, _complex_step_jacobian(kink, theta), rtol=1e-14, atol=1e-15)
    assert_array_equal(kink.hessian(theta, np.ones(h.size)), np.zeros((6, 6)))
    assert_allclose(kink.weights, design["w"])


def test_scaled_rows_jacobian_and_curvature(design: dict[str, Vec]) -> None:
    basis = BernsteinBasis(3, (0.0, 1.0))
    theta = np.array([-1.0, -0.2, 0.4, 1.1, 0.3, -0.5, 0.7])
    kink = laplace_kink_rows(
        basis, design["y"], design["X"], design["w"], design["offset"], design["S"], {}
    )
    assert kink is not None and kink.curved
    h, J = kink(theta)
    h_expected = _closed_form_h(
        theta, basis.evaluate(design["y"]), design["X"], design["offset"], design["S"]
    )
    assert_allclose(h, h_expected, rtol=1e-14, atol=1e-15)
    assert_allclose(J, _complex_step_jacobian(kink, theta), rtol=1e-13, atol=1e-15)
    # Σ v_i ∇²h_i by complex step on vᵀJ.
    v = np.linspace(-1.0, 1.0, h.size)
    expected = np.empty((theta.size, theta.size))
    for j in range(theta.size):
        t = theta.astype(np.complex128)
        t[j] += 1e-30j
        p, q = kink.B.shape[1], kink.X.shape[1]
        h0 = kink.B @ t[:p]
        assert kink.S is not None
        f = np.exp(0.5 * (kink.S @ t[p + q :]))
        Jc = np.hstack(
            [kink.B * f[:, None], kink.X + 0j, 0.5 * (h0 * f)[:, None] * kink.S]
        )
        expected[:, j] = (v @ Jc).imag / 1e-30
    H = kink.hessian(theta, v)
    assert_allclose(H, expected, rtol=1e-13, atol=1e-14)
    assert_array_equal(H, H.T)


def test_interaction_rows_use_the_tensor_design(design: dict[str, Vec]) -> None:
    basis = InteractionBasis(
        BernsteinBasis(2, (0.0, 1.0)), BernsteinBasis(1, (-3.0, 3.0))
    )
    x = design["X"][:, :1]
    theta = np.linspace(-1.0, 1.0, basis.n_params)
    kink = laplace_kink_rows(basis, design["y"], x, design["w"], None, None, {})
    assert kink is not None
    assert kink.X.shape == (design["y"].size, 0)
    h, J = kink(theta)
    assert_allclose(J, basis.evaluate(design["y"], x))
    n = design["y"].size
    expected = _closed_form_h(
        theta, basis.evaluate(design["y"], x), np.zeros((n, 0)), np.zeros(n)
    )
    assert_allclose(h, expected, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("scaled", [False, True])
def test_roundoff_bounds_the_rounding_error(
    design: dict[str, Vec], scaled: bool
) -> None:
    """γ_m Σ|terms| by its formula, and no smaller than the true error."""
    from fractions import Fraction

    basis = BernsteinBasis(3, (0.0, 1.0))
    theta = np.array([-1e6, -0.2, 0.4, 1e6, 0.3, -0.5] + ([0.7] if scaled else []))
    S = design["S"] if scaled else None
    kink = laplace_kink_rows(
        basis, design["y"], design["X"], design["w"], design["offset"], S, {}
    )
    assert kink is not None
    bound = kink.roundoff(theta)
    f = np.ones(kink.rows.size) if S is None else np.exp(0.5 * S[:, 0] * 0.7)
    terms = (
        np.abs(kink.B * theta[:4] * f[:, None]).sum(axis=1)
        + np.abs(kink.X * theta[4:6]).sum(axis=1)
        + np.abs(kink.offset)
    )
    m_eps = (2 * theta.size + 10) * np.finfo(float).eps
    assert_allclose(bound, m_eps / (1 - m_eps) * terms, rtol=1e-14)
    if not scaled:  # exact rational arithmetic on the stored rows
        h, _ = kink(theta)
        for i in range(h.size):
            row = [*kink.B[i], *kink.X[i]]
            exact = sum(
                (Fraction(a) * Fraction(t) for a, t in zip(row, theta, strict=True)),
                Fraction(kink.offset[i]),
            )
            assert abs(Fraction(h[i]) - exact) <= Fraction(bound[i])


def test_only_positive_weight_exact_rows_are_candidates(design: dict[str, Vec]) -> None:
    y = design["y"]
    n = y.size
    exact = y.copy()
    exact[[0, 3]] = np.nan  # right-censored
    cd = CensoredData(
        exact=exact,
        lower=y.copy(),
        upper=np.where(np.isnan(exact), np.inf, y),
    )
    w = np.full(n, 1.0)
    w[5] = 0.0
    w = w / w.sum()
    kink = laplace_kink_rows(BernsteinBasis(3, (0.0, 1.0)), cd, None, w, None, None, {})
    assert kink is not None
    assert kink.rows.tolist() == [i for i in range(n) if i not in (0, 3, 5)]
    assert_allclose(kink.weights, w[kink.rows])


def test_censored_only_fit_has_no_kink_rows(design: dict[str, Vec]) -> None:
    y = design["y"]
    cd = CensoredData(
        exact=np.full(y.size, np.nan), lower=y.copy(), upper=np.full(y.size, np.inf)
    )
    out = laplace_kink_rows(
        BernsteinBasis(3, (0.0, 1.0)), cd, None, design["w"], None, None, {}
    )
    assert out is None


def test_rows_pins_make_constant_are_not_candidates(design: dict[str, Vec]) -> None:
    # Every basis coefficient pinned: only rows with a non-zero free covariate
    # still move h.
    X = design["X"].copy()
    X[[1, 4], :] = 0.0
    X[[2], 1] = 0.0
    pins = {0: -1.0, 1: -0.2, 2: 0.4, 3: 1.1, 4: 0.3}  # θ_b and β₁ fixed
    kink = laplace_kink_rows(
        BernsteinBasis(3, (0.0, 1.0)), design["y"], X, design["w"], None, None, pins
    )
    assert kink is not None
    moves = X[:, 1] != 0.0
    assert kink.rows.tolist() == np.flatnonzero(moves).tolist()


def test_one_observation(design: dict[str, Vec]) -> None:
    kink = laplace_kink_rows(
        BernsteinBasis(1, (0.0, 1.0)), design["y"][:1], None, np.ones(1), None, None, {}
    )
    assert kink is not None
    h, J = kink(np.array([-1.0, 1.0]))
    assert h.shape == (1,) and J.shape == (1, 2)


def test_empty_input_has_no_kink_rows() -> None:
    out = laplace_kink_rows(
        BernsteinBasis(1, (0.0, 1.0)), np.zeros(0), None, np.zeros(0), None, None, {}
    )
    assert out is None


def test_misshaped_weights_raise(design: dict[str, Vec]) -> None:
    with pytest.raises(ValueError, match="solver_weights"):
        laplace_kink_rows(
            BernsteinBasis(3, (0.0, 1.0)), design["y"], None, np.ones(3), None, None, {}
        )


def test_interaction_without_covariates_raises(design: dict[str, Vec]) -> None:
    basis = InteractionBasis(
        BernsteinBasis(2, (0.0, 1.0)), BernsteinBasis(1, (-3.0, 3.0))
    )
    with pytest.raises(ValueError, match="covariates X"):
        laplace_kink_rows(basis, design["y"], None, design["w"], None, None, {})


def test_nan_theta_propagates(design: dict[str, Vec]) -> None:
    kink = laplace_kink_rows(
        BernsteinBasis(3, (0.0, 1.0)), design["y"], None, design["w"], None, None, {}
    )
    assert kink is not None
    h, _ = kink(np.array([np.nan, 0.0, 0.0, 0.0]))
    assert np.isnan(h).any()
