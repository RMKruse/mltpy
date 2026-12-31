"""The fitted-transformation module (#317, #320).

On the shift layout ``h(y|x) = a(y)ᵀθ_b · exp(0.5·x_sᵀγ) + x_dᵀβ + offset``
and on the interaction layout ``h(y|x) = a(y)ᵀΘ b(x) · exp(0.5·x_sᵀγ) +
offset``, at a fixed θ,
checked against R ``mlt`` (``predict(type = "trafo")`` on unfitted
``ctm``s, ``reference/generate_transformation_reference.R``), against the
closed form, and its θ-gradients against finite differences.
"""

import json
import pathlib
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mltpy._transformation import (
    ArgNames,
    Evaluation,
    InteractionTransformation,
    RowBaseline,
    ShiftTransformation,
    _split_interaction_theta,
    _split_theta_scaled,
    fitted_transformation,
)
from mltpy.basis import (
    BernsteinBasis,
    InteractionBasis,
    LogBernsteinBasis,
    PolynomialBasis,
    _bernstein_assembled_cache,
    _clear_bernstein_assembled_cache,
)

REFERENCE = pathlib.Path(__file__).parent.parent / "reference" / "transformation"
DESIGNS = [
    "bernstein_none",
    "bernstein_shift",
    "bernstein_shift_scale",
    "log_bernstein_shift",
]


def _load(name: str) -> dict:
    return json.loads((REFERENCE / f"{name}.json").read_text())


def _from_reference(ref: dict) -> tuple[ShiftTransformation, dict]:
    inp = ref["input"]
    cls = LogBernsteinBasis if inp["basis"] == "log_bernstein" else BernsteinBasis
    basis = cls(order=inp["order"], support=tuple(inp["support"]))
    X = None if inp["X"] is None else np.array(inp["X"], dtype=float)
    X_s = None if inp["X_scale"] is None else np.array(inp["X_scale"], dtype=float)
    t = fitted_transformation(basis, np.array(inp["theta"], dtype=float), X_s)
    assert isinstance(t, ShiftTransformation)
    args = {"y": np.array(inp["y"], dtype=float), "X": X, "X_s": X_s}
    return t, args


@pytest.fixture
def scaled() -> ShiftTransformation:
    """Order 3 on (0, 10), two shift and two scaling coefficients."""
    basis = BernsteinBasis(order=3, support=(0.0, 10.0))
    theta = np.array([-2.0, -0.5, 0.7, 1.9, 0.3, -0.8, 0.6, -0.35])
    t = fitted_transformation(basis, theta, np.zeros((1, 2)))
    assert isinstance(t, ShiftTransformation)
    return t


@pytest.fixture
def rows() -> dict[str, np.ndarray]:
    return {
        "y": np.array([0.0, 2.5, 6.1, 10.0]),
        "X": np.array([[0.3, 1.0], [-1.0, 2.0], [0.5, 0.0], [1.4, -0.5]]),
        "X_s": np.array([[0.4, 0.1], [-0.2, 0.9], [1.0, -0.6], [0.0, 0.3]]),
        "offset": np.array([0.25, -1.0, 0.0, 3.5]),
    }


# ---------------------------------------------------------------------------
# The factory and the blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q_s", "n_theta", "q_d"),
    [(0, 4, 0), (0, 6, 2), (2, 6, 0), (2, 9, 3)],
)
def test_factory_block_sizes(q_s: int, n_theta: int, q_d: int) -> None:
    basis = BernsteinBasis(order=3, support=(0.0, 1.0))
    theta = np.arange(n_theta, dtype=float)
    scaling = None if q_s == 0 else np.zeros((5, q_s))
    t = fitted_transformation(basis, theta, scaling)
    assert isinstance(t, ShiftTransformation)
    assert (t.p, t.q_d, t.q_s, t.n_params) == (4, q_d, q_s, n_theta)
    assert_array_equal(t.theta_b, theta[:4])
    assert_array_equal(t.beta, theta[4 : 4 + q_d])
    assert_array_equal(t.gamma, theta[4 + q_d :])
    # Absent blocks are arrays of length zero, not None.
    assert t.beta.shape == (q_d,)
    assert t.gamma.shape == (q_s,)


def test_factory_copies_theta_read_only() -> None:
    basis = BernsteinBasis(order=1, support=(0.0, 1.0))
    theta = np.array([0.0, 1.0, 2.0])
    t = fitted_transformation(basis, theta, None)
    theta[0] = 99.0
    assert t.theta[0] == 0.0
    assert not t.theta.flags.writeable


def test_factory_negative_remainder_raises() -> None:
    basis = BernsteinBasis(order=3, support=(0.0, 1.0))
    with pytest.raises(ValueError, match=r"q_d = -1 would be negative"):
        fitted_transformation(basis, np.zeros(5), np.zeros((2, 2)))


def test_shift_transformation_rejects_wrong_theta_length() -> None:
    basis = BernsteinBasis(order=1, support=(0.0, 1.0))
    with pytest.raises(ValueError, match="length p \\+ q_d \\+ q_s = 3"):
        ShiftTransformation(basis=basis, theta=np.zeros(4), p=2, q_d=1, q_s=0)


@pytest.mark.parametrize(("q_d", "q_s"), [(0, 0), (2, 0), (0, 1), (2, 1)])
def test_split_theta_scaled_keeps_none_contract(q_d: int, q_s: int) -> None:
    theta = np.arange(3 + q_d + q_s, dtype=float)
    theta_b, beta, gamma = _split_theta_scaled(theta, 3, q_d, q_s)
    assert_array_equal(theta_b, theta[:3])
    assert (beta is None) == (q_d == 0)
    assert (gamma is None) == (q_s == 0)


# ---------------------------------------------------------------------------
# R reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", DESIGNS)
def test_evaluate_matches_r(name: str) -> None:
    ref = _load(name)
    t, args = _from_reference(ref)
    ev = t.evaluate(args["y"], args["X"], args["X_s"], None)
    assert_allclose(ev.h, ref["expected"]["h"], rtol=1e-6, atol=1e-10)
    assert_allclose(ev.h_prime, ref["expected"]["h_prime"], rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("name", DESIGNS)
def test_offset_adds_to_r_h(name: str) -> None:
    """``h`` with an offset is R's ``h`` plus the offset; ``h'`` ignores it."""
    ref = _load(name)
    t, args = _from_reference(ref)
    offset = np.linspace(-1.5, 2.0, args["y"].size)
    ev = t.evaluate(args["y"], args["X"], args["X_s"], offset)
    expected = np.asarray(ref["expected"]["h"]) + offset
    assert_allclose(ev.h, expected, rtol=1e-6, atol=1e-10)
    assert_allclose(ev.h_prime, ref["expected"]["h_prime"], rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("name", DESIGNS)
def test_row_terms_and_baseline_compose_to_h(name: str) -> None:
    ref = _load(name)
    t, args = _from_reference(ref)
    s, m = t.row_terms(args["X"], args["X_s"], None)
    g = t.baseline(args["y"], args["X"])
    assert_allclose(g * s + m, ref["expected"]["h"], rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# Closed form
# ---------------------------------------------------------------------------


def test_evaluate_closed_form(scaled: ShiftTransformation, rows: dict) -> None:
    ev = scaled.evaluate(rows["y"], rows["X"], rows["X_s"], rows["offset"])
    B = scaled.basis.evaluate(rows["y"])
    D = scaled.basis.derivative(rows["y"])
    s = np.exp(0.5 * rows["X_s"] @ scaled.gamma)
    h = (B @ scaled.theta_b) * s + rows["X"] @ scaled.beta + rows["offset"]
    assert_allclose(ev.h, h, rtol=1e-14)
    assert_allclose(ev.h_prime, (D @ scaled.theta_b) * s, rtol=1e-14)
    assert ev.dh_dtheta is None
    assert ev.dhprime_dtheta is None


def test_row_terms_defaults_without_inputs() -> None:
    basis = BernsteinBasis(order=2, support=(0.0, 1.0))
    t = fitted_transformation(basis, np.array([0.0, 1.0, 2.0]), None)
    s, m = t.row_terms(None, None, None)
    assert_array_equal(s, [1.0])
    assert_array_equal(m, [0.0])


def test_row_terms_offset_only() -> None:
    basis = BernsteinBasis(order=2, support=(0.0, 1.0))
    t = fitted_transformation(basis, np.array([0.0, 1.0, 2.0]), None)
    s, m = t.row_terms(None, None, np.array([0.5, -1.0]))
    assert_array_equal(s, [1.0, 1.0])
    assert_array_equal(m, [0.5, -1.0])


def test_evaluate_without_covariates_is_baseline() -> None:
    basis = LogBernsteinBasis(order=3, support=(0.5, 20.0))
    t = fitted_transformation(basis, np.array([-2.0, -0.5, 0.7, 1.9]), None)
    y = np.array([0.5, 3.0, 20.0])
    ev = t.evaluate(y, None, None, None)
    assert_array_equal(ev.h, t.baseline(y, None))


# ---------------------------------------------------------------------------
# Jacobians
# ---------------------------------------------------------------------------


def _fd_jacobian(
    t: ShiftTransformation, rows: dict, attr: str, step: float = 1e-6
) -> np.ndarray:
    """Central differences of ``h`` or ``h'`` in θ (test reference only)."""
    cols = []
    for j in range(t.n_params):
        e = np.zeros(t.n_params)
        e[j] = step
        vals = []
        for sign in (1.0, -1.0):
            tj = ShiftTransformation(
                basis=t.basis, theta=t.theta + sign * e, p=t.p, q_d=t.q_d, q_s=t.q_s
            )
            ev = tj.evaluate(rows["y"], rows["X"], rows["X_s"], rows["offset"])
            vals.append(getattr(ev, attr))
        cols.append((vals[0] - vals[1]) / (2.0 * step))
    return np.column_stack(cols)


@pytest.mark.parametrize(
    ("q_d", "q_s"), [(0, 0), (2, 0), (0, 2), (2, 2)], ids=["none", "d", "s", "ds"]
)
def test_jacobians_match_finite_differences(q_d: int, q_s: int, rows: dict) -> None:
    basis = BernsteinBasis(order=3, support=(0.0, 10.0))
    theta = np.array([-2.0, -0.5, 0.7, 1.9, 0.3, -0.8, 0.6, -0.35])
    theta = np.concatenate([theta[:4], theta[4 : 4 + q_d], theta[6 : 6 + q_s]])
    t = fitted_transformation(basis, theta, np.zeros((1, q_s)) if q_s else None)
    assert isinstance(t, ShiftTransformation)
    r = dict(rows)
    r["X"] = rows["X"] if q_d else None
    r["X_s"] = rows["X_s"] if q_s else None
    ev = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"], jacobian=True)
    assert ev.dh_dtheta is not None
    assert ev.dhprime_dtheta is not None
    assert ev.dh_dtheta.shape == (4, t.n_params)
    assert_allclose(ev.dh_dtheta, _fd_jacobian(t, r, "h"), rtol=1e-7, atol=1e-8)
    assert_allclose(
        ev.dhprime_dtheta, _fd_jacobian(t, r, "h_prime"), rtol=1e-7, atol=1e-8
    )
    # h and h' do not change with jacobian=True.
    plain = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"])
    assert_array_equal(ev.h, plain.h)
    assert_array_equal(ev.h_prime, plain.h_prime)


def test_jacobian_of_log_bernstein_matches_finite_differences() -> None:
    ref = _load("log_bernstein_shift")
    t, args = _from_reference(ref)
    r = {**args, "offset": None}
    ev = t.evaluate(r["y"], r["X"], None, None, jacobian=True)
    assert_allclose(ev.dh_dtheta, _fd_jacobian(t, r, "h"), rtol=1e-7, atol=1e-8)
    assert_allclose(
        ev.dhprime_dtheta, _fd_jacobian(t, r, "h_prime"), rtol=1e-7, atol=1e-8
    )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_input(scaled: ShiftTransformation) -> None:
    ev = scaled.evaluate(
        np.empty(0), np.empty((0, 2)), np.empty((0, 2)), np.empty(0), jacobian=True
    )
    assert ev.h.shape == (0,)
    assert ev.h_prime.shape == (0,)
    assert ev.dh_dtheta is not None
    assert ev.dh_dtheta.shape == (0, scaled.n_params)
    assert ev.dhprime_dtheta is not None
    assert ev.dhprime_dtheta.shape == (0, scaled.n_params)


def test_empty_y_broadcasts_single_row(scaled: ShiftTransformation, rows: dict) -> None:
    ev = scaled.evaluate(np.empty(0), rows["X"][:1], rows["X_s"][:1], None)
    assert ev.h.shape == (0,)


def test_one_observation(scaled: ShiftTransformation, rows: dict) -> None:
    full = scaled.evaluate(rows["y"], rows["X"], rows["X_s"], rows["offset"])
    one = scaled.evaluate(
        rows["y"][2:3], rows["X"][2:3], rows["X_s"][2:3], rows["offset"][2:3]
    )
    assert one.h.shape == (1,)
    assert_allclose(one.h, full.h[2:3], rtol=1e-15)
    assert_allclose(one.h_prime, full.h_prime[2:3], rtol=1e-15)


@pytest.mark.parametrize("which", ["X", "X_s", "offset", "all"])
def test_single_row_broadcasts(
    scaled: ShiftTransformation, rows: dict, which: str
) -> None:
    keys = ["X", "X_s", "offset"] if which == "all" else [which]
    single = {k: rows[k][1:2] if k in keys else None for k in ["X", "X_s", "offset"]}
    tiled = {
        k: np.repeat(rows[k][1:2], 4, axis=0) if k in keys else rows[k]
        for k in ["X", "X_s", "offset"]
    }
    for k in ["X", "X_s", "offset"]:
        if single[k] is None:
            single[k] = rows[k]
    got = scaled.evaluate(
        rows["y"], single["X"], single["X_s"], single["offset"], jacobian=True
    )
    want = scaled.evaluate(
        rows["y"], tiled["X"], tiled["X_s"], tiled["offset"], jacobian=True
    )
    assert_array_equal(got.h, want.h)
    assert_array_equal(got.h_prime, want.h_prime)
    assert_array_equal(got.dh_dtheta, want.dh_dtheta)
    assert_array_equal(got.dhprime_dtheta, want.dhprime_dtheta)


def test_row_terms_broadcast_single_row(
    scaled: ShiftTransformation, rows: dict
) -> None:
    s, m = scaled.row_terms(rows["X"], rows["X_s"][:1], None)
    assert s.shape == (4,)
    assert_allclose(s, np.exp(0.5 * rows["X_s"][0] @ scaled.gamma))
    assert_allclose(m, rows["X"] @ scaled.beta)


def test_nan_in_y_propagates(scaled: ShiftTransformation, rows: dict) -> None:
    y = rows["y"].copy()
    y[1] = np.nan
    ev = scaled.evaluate(y, rows["X"], rows["X_s"], rows["offset"], jacobian=True)
    assert np.isnan(ev.h[1])
    assert np.isnan(ev.h_prime[1])
    assert np.all(np.isfinite(np.delete(ev.h, 1)))
    assert ev.dh_dtheta is not None
    assert np.all(np.isnan(ev.dh_dtheta[1, : scaled.p]))
    assert np.all(np.isfinite(np.delete(ev.dh_dtheta, 1, axis=0)))


def test_boundary_values_are_coefficient_ends() -> None:
    """``h_0(a) = θ_b[0]`` and ``h_0(b) = θ_b[-1]`` on a Bernstein basis."""
    basis = BernsteinBasis(order=4, support=(-2.0, 3.0))
    theta_b = np.array([-1.0, -0.2, 0.4, 1.1, 2.5])
    t = fitted_transformation(basis, theta_b, None)
    assert_allclose(t.baseline(np.array([-2.0, 3.0]), None), [-1.0, 2.5], rtol=1e-15)


def test_large_scaling_stays_finite_in_log_scale() -> None:
    """A large ``x_sᵀγ`` overflows only past exp's range, never earlier."""
    basis = BernsteinBasis(order=1, support=(0.0, 1.0))
    t = fitted_transformation(basis, np.array([-1.0, 1.0, 2.0]), np.zeros((1, 1)))
    ev = t.evaluate(np.array([0.25, 0.75]), None, np.array([[600.0], [-600.0]]), None)
    assert_allclose(ev.h, [-0.5 * np.exp(600.0), 0.5 * np.exp(-600.0)], rtol=1e-13)
    assert np.all(ev.h_prime > 0)


def test_evaluation_is_frozen() -> None:
    ev = Evaluation(h=np.zeros(1), h_prime=np.zeros(1))
    with pytest.raises(AttributeError):
        ev.h = np.ones(1)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.fixture
def plain() -> ShiftTransformation:
    """Order 2, no shift, no scaling."""
    t = fitted_transformation(
        BernsteinBasis(order=2, support=(0.0, 1.0)), np.array([0.0, 1.0, 2.0]), None
    )
    assert isinstance(t, ShiftTransformation)
    return t


def test_x_on_model_without_shift_raises(plain: ShiftTransformation) -> None:
    with pytest.raises(ValueError, match=r"^X must be None.*shape \(2, 1\)"):
        plain.evaluate(np.array([0.1, 0.2]), np.ones((2, 1)), None, None)


def test_x_scale_on_model_without_scaling_raises(plain: ShiftTransformation) -> None:
    with pytest.raises(ValueError, match=r"^X_scale must be None"):
        plain.evaluate(np.array([0.1]), None, np.ones((1, 1)), None)


def test_missing_x_raises(scaled: ShiftTransformation, rows: dict) -> None:
    with pytest.raises(ValueError, match=r"^X must be provided.*shape \(m, 2\).*None"):
        scaled.evaluate(rows["y"], None, rows["X_s"], None)


def test_missing_x_scale_raises(scaled: ShiftTransformation, rows: dict) -> None:
    with pytest.raises(ValueError, match=r"^X_scale must be provided"):
        scaled.row_terms(rows["X"], None, None)


@pytest.mark.parametrize("shape", [(4, 3), (4,), (4, 2, 1)])
def test_wrong_column_count_raises(
    scaled: ShiftTransformation, rows: dict, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match=r"^X must have shape \(m, 2\)"):
        scaled.evaluate(rows["y"], np.ones(shape), rows["X_s"], None)


def test_row_count_mismatch_raises(scaled: ShiftTransformation, rows: dict) -> None:
    with pytest.raises(ValueError, match=r"^X has 3 rows, expected 1 or 4"):
        scaled.evaluate(rows["y"], rows["X"][:3], rows["X_s"], None)


def test_row_terms_mismatch_raises(scaled: ShiftTransformation, rows: dict) -> None:
    with pytest.raises(ValueError, match=r"^X_scale has 3 rows, expected 1 or 4"):
        scaled.row_terms(rows["X"], rows["X_s"][:3], None)


def test_single_y_does_not_broadcast_against_rows(
    scaled: ShiftTransformation, rows: dict
) -> None:
    with pytest.raises(ValueError, match=r"^X has 4 rows, expected 1 or 1"):
        scaled.evaluate(rows["y"][:1], rows["X"], rows["X_s"][:1], None)


@pytest.mark.parametrize(
    ("offset", "match"),
    [
        (np.ones((2, 1)), r"^offset must be 1-D"),
        (np.array([0.0, np.nan]), r"^offset must be finite.*1 non-finite.*index 1"),
        (np.array([0.0, np.inf]), r"^offset must be finite"),
        (np.ones(3), r"^offset has 3 rows, expected 1 or 2"),
    ],
)
def test_bad_offset_raises(
    plain: ShiftTransformation, offset: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        plain.evaluate(np.array([0.1, 0.2]), None, None, offset)


def test_baseline_validates_x(plain: ShiftTransformation) -> None:
    with pytest.raises(ValueError, match=r"^X must be None"):
        plain.baseline(np.array([0.1]), np.ones((1, 1)))


def test_y_outside_support_raises(plain: ShiftTransformation) -> None:
    with pytest.raises(ValueError, match="outside support"):
        plain.evaluate(np.array([1.5]), None, None, None)


def test_errors_use_caller_names(scaled: ShiftTransformation, rows: dict) -> None:
    names = ArgNames(y="y_new", X="X_new", X_scale="X_scale_new", offset="off_new")
    with pytest.raises(ValueError, match=r"^X_new must be provided"):
        scaled.evaluate(rows["y"], None, rows["X_s"], None, names=names)
    with pytest.raises(
        ValueError, match=r"^X_scale_new has 2 rows, .* the 4 values of y_new\.$"
    ):
        scaled.evaluate(rows["y"], rows["X"], rows["X_s"][:2], None, names=names)
    with pytest.raises(ValueError, match=r"^off_new must be finite"):
        scaled.evaluate(
            rows["y"], rows["X"], rows["X_s"], np.full(4, np.nan), names=names
        )


# ---------------------------------------------------------------------------
# The quantile path's needs (#318): row terms against m responses, the
# baseline's y-derivative, and value-only baseline evaluations
# ---------------------------------------------------------------------------


def test_row_terms_broadcast_to_m(scaled: ShiftTransformation, rows: dict) -> None:
    s, m = scaled.row_terms(rows["X"][:1], rows["X_s"][:1], None, n_rows=4)
    assert s.shape == m.shape == (4,)
    assert_array_equal(s, np.full(4, np.exp(0.5 * rows["X_s"][0] @ scaled.gamma)))
    assert_array_equal(m, np.full(4, rows["X"][0] @ scaled.beta))


def test_row_terms_without_inputs_fill_m(plain: ShiftTransformation) -> None:
    s, m = plain.row_terms(None, None, None, n_rows=3)
    assert_array_equal(s, np.ones(3))
    assert_array_equal(m, np.zeros(3))


def test_row_terms_with_m_zero(scaled: ShiftTransformation, rows: dict) -> None:
    s, m = scaled.row_terms(rows["X"][:1], rows["X_s"][:1], None, n_rows=0)
    assert s.shape == m.shape == (0,)


def test_row_terms_with_m_match_evaluate(
    scaled: ShiftTransformation, rows: dict
) -> None:
    s, m = scaled.row_terms(rows["X"], rows["X_s"], rows["offset"], n_rows=4)
    ev = scaled.evaluate(rows["y"], rows["X"], rows["X_s"], rows["offset"])
    # m = x_dᵀβ + offset is summed before g·s is added: only rounding differs.
    assert_allclose(scaled.baseline(rows["y"]) * s + m, ev.h, rtol=1e-14)


def test_row_terms_with_m_mismatch_names_y(
    scaled: ShiftTransformation, rows: dict
) -> None:
    names = ArgNames(y="y_new", X="X_new", X_scale="X_scale_new", offset="off_new")
    with pytest.raises(
        ValueError, match=r"^X_new has 4 rows, expected 1 or 2 to match the 2 values"
    ):
        scaled.row_terms(rows["X"], rows["X_s"][:1], None, n_rows=2, names=names)


@pytest.mark.parametrize("name", DESIGNS)
def test_baseline_derivative_matches_r(name: str) -> None:
    """R's ``h' = g'·s``: the baseline derivative times the row scale."""
    ref = _load(name)
    t, args = _from_reference(ref)
    s, _ = t.row_terms(args["X"], args["X_s"], None, n_rows=args["y"].size)
    gp = t.baseline_derivative(args["y"], args["X"])
    assert_allclose(gp * s, ref["expected"]["h_prime"], rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize(
    "basis",
    [
        BernsteinBasis(order=3, support=(0.0, 10.0)),
        LogBernsteinBasis(order=3, support=(0.5, 20.0)),
    ],
    ids=["bernstein", "log_bernstein"],
)
def test_baseline_derivative_is_h_prime_without_scaling(basis: Any) -> None:
    t = fitted_transformation(basis, np.array([-2.0, -0.5, 0.7, 1.9]), None)
    lo, hi = basis.support
    y = np.array([lo, 0.5 * (lo + hi), hi])
    ev = t.evaluate(y, None, None, None)
    assert_array_equal(t.baseline_derivative(y), ev.h_prime)
    assert_array_equal(t.baseline_derivative(y), basis.derivative(y) @ t.theta_b)


def test_baseline_derivative_matches_finite_differences(
    scaled: ShiftTransformation,
) -> None:
    y = np.array([1.0, 4.2, 8.5])
    step = 1e-6
    fd = (scaled.baseline(y + step) - scaled.baseline(y - step)) / (2.0 * step)
    assert_allclose(scaled.baseline_derivative(y), fd, rtol=1e-8)


def test_baseline_derivative_empty_and_errors(plain: ShiftTransformation) -> None:
    assert plain.baseline_derivative(np.empty(0)).shape == (0,)
    with pytest.raises(ValueError, match=r"^X must be None"):
        plain.baseline_derivative(np.array([0.1]), np.ones((1, 1)))
    with pytest.raises(ValueError, match="outside support"):
        plain.baseline_derivative(np.array([1.5]))


@pytest.mark.parametrize(
    "basis",
    [
        BernsteinBasis(order=3, support=(0.0, 10.0)),
        LogBernsteinBasis(order=3, support=(0.5, 20.0)),
        PolynomialBasis(order=3, support=(0.0, 10.0)),
    ],
    ids=["bernstein", "log_bernstein", "polynomial"],
)
def test_baseline_equals_the_cached_design(basis: Any) -> None:
    """Value-only evaluation, bit for bit the basis design times ``θ_b``."""
    t = fitted_transformation(basis, np.array([-2.0, -0.5, 0.7, 1.9]), None)
    lo, hi = basis.support
    y = np.linspace(lo, hi, 7)
    assert_array_equal(t.baseline(y), basis.evaluate(y) @ t.theta_b)


def test_baseline_leaves_the_global_cache_untouched(
    plain: ShiftTransformation,
) -> None:
    _clear_bernstein_assembled_cache()
    try:
        plain.baseline(np.linspace(0.0, 1.0, 11))
        assert len(_bernstein_assembled_cache) == 0
    finally:
        _clear_bernstein_assembled_cache()


# ===========================================================================
# The interaction layout [vec_C(Θ) | γ] (#320)
# ===========================================================================

IA_THETA = np.array(
    [
        [-2.0, -1.4, -2.6],
        [-0.5, 0.1, -0.9],
        [0.7, 1.2, 0.3],
        [1.9, 2.8, 1.1],
    ]
)
IA_GAMMA = np.array([0.45, -0.3])


def _ia_basis() -> InteractionBasis:
    """Bernstein y (order 3 on (0, 10)) x Bernstein x (order 2 on (-1, 2))."""
    return InteractionBasis(
        y_basis=BernsteinBasis(order=3, support=(0.0, 10.0)),
        x_basis=BernsteinBasis(order=2, support=(-1.0, 2.0)),
    )


def _ia(q_s: int) -> InteractionTransformation:
    theta = np.concatenate([IA_THETA.ravel(), IA_GAMMA[:q_s]])
    t = fitted_transformation(_ia_basis(), theta, np.zeros((1, q_s)) if q_s else None)
    assert isinstance(t, InteractionTransformation)
    return t


@pytest.fixture
def ia_ref() -> dict:
    return _load("interaction_bernstein")


@pytest.fixture
def ia_rows(ia_ref: dict) -> dict[str, np.ndarray]:
    y = np.array(ia_ref["input"]["y"], dtype=float)
    return {
        "y": y,
        "X": np.array(ia_ref["input"]["x"], dtype=float),
        "X_s": np.column_stack(
            [np.linspace(-1.3, 1.0, y.size), np.linspace(0.9, -1.0, y.size)]
        ),
        "offset": np.linspace(-0.75, 1.5, y.size),
    }


# ---------------------------------------------------------------------------
# The factory and the blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q_s", [0, 2])
def test_factory_builds_interaction(q_s: int) -> None:
    t = _ia(q_s)
    assert t.n_params == 12 + q_s
    assert t.Theta.shape == (4, 3)
    assert_array_equal(t.Theta, IA_THETA)
    # theta[i*q + j] = Θ[i, j] (row-major).
    assert t.theta[1 * 3 + 2] == IA_THETA[1, 2]
    assert_array_equal(t.gamma, IA_GAMMA[:q_s])
    assert t.gamma.shape == (q_s,)
    assert not t.theta.flags.writeable
    assert not t.Theta.flags.writeable
    # The shift-only blocks do not exist on the interaction layout.
    for name in ("theta_b", "beta", "p", "q_d"):
        assert not hasattr(t, name)


def test_factory_interaction_copies_theta() -> None:
    theta = IA_THETA.ravel().copy()
    t = fitted_transformation(_ia_basis(), theta, None)
    theta[0] = 99.0
    assert t.theta[0] == IA_THETA[0, 0]


@pytest.mark.parametrize(
    ("n_theta", "scaling"), [(11, None), (13, None), (12, np.zeros((1, 2)))]
)
def test_factory_interaction_wrong_length_raises(
    n_theta: int, scaling: np.ndarray | None
) -> None:
    with pytest.raises(ValueError, match=r"^theta must be 1-D of length p·q \+ q_s"):
        fitted_transformation(_ia_basis(), np.zeros(n_theta), scaling)


@pytest.mark.parametrize("q_s", [0, 2])
def test_split_interaction_theta(q_s: int) -> None:
    theta = np.arange(12 + q_s, dtype=float)
    vec, gamma = _split_interaction_theta(theta, 12)
    assert_array_equal(vec, theta[:12])
    assert_array_equal(gamma, theta[12:])
    assert gamma.shape == (q_s,)


# ---------------------------------------------------------------------------
# R reference (an unscaled interacting ctm; R's predict() fails on scaled
# ones, see reference/generate_transformation_reference.R)
# ---------------------------------------------------------------------------


def test_interaction_matches_r(ia_ref: dict, ia_rows: dict) -> None:
    t = _ia(0)
    assert_array_equal(t.theta, ia_ref["input"]["theta"])
    ev = t.evaluate(ia_rows["y"], ia_rows["X"], None, None)
    assert_allclose(ev.h, ia_ref["expected"]["h"], rtol=1e-6, atol=1e-10)
    assert_allclose(ev.h_prime, ia_ref["expected"]["h_prime"], rtol=1e-6, atol=1e-10)
    assert_allclose(
        t.baseline(ia_rows["y"], ia_rows["X"]),
        ia_ref["expected"]["h"],
        rtol=1e-6,
        atol=1e-10,
    )
    assert_allclose(
        t.baseline_derivative(ia_rows["y"], ia_rows["X"]),
        ia_ref["expected"]["h_prime"],
        rtol=1e-6,
        atol=1e-10,
    )


def test_interaction_scaled_and_offset_against_r(ia_ref: dict, ia_rows: dict) -> None:
    """``h = h_R · exp(0.5·x_sᵀγ) + offset`` and ``h' = h'_R · exp(0.5·x_sᵀγ)``."""
    t = _ia(2)
    r = ia_rows
    ev = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"])
    s = np.exp(0.5 * r["X_s"] @ IA_GAMMA)
    h_r = np.asarray(ia_ref["expected"]["h"])
    hp_r = np.asarray(ia_ref["expected"]["h_prime"])
    assert_allclose(ev.h, h_r * s + r["offset"], rtol=1e-6, atol=1e-10)
    assert_allclose(ev.h_prime, hp_r * s, rtol=1e-6, atol=1e-10)
    s_rows, m_rows = t.row_terms(r["X"], r["X_s"], r["offset"])
    assert_allclose(s_rows, s, rtol=1e-15)
    assert_array_equal(m_rows, r["offset"])


def test_interaction_boundary_values_are_theta_rows(ia_rows: dict) -> None:
    """``g(a|x) = Θ[0, :]·b(x)`` and ``g(b|x) = Θ[-1, :]·b(x)``."""
    t = _ia(0)
    x = ia_rows["X"]
    b_x = t.basis.x_basis.evaluate(x)
    rb = t.row_baseline(x)
    assert isinstance(rb, RowBaseline)
    assert_allclose(rb.at(0.0), b_x @ IA_THETA[0], rtol=1e-14)
    assert_allclose(rb.at(10.0), b_x @ IA_THETA[-1], rtol=1e-14)
    assert_allclose(
        t.baseline(np.full(x.size, 10.0), x), b_x @ IA_THETA[-1], rtol=1e-14
    )


# ---------------------------------------------------------------------------
# Closed form and Jacobians
# ---------------------------------------------------------------------------


def test_interaction_closed_form_against_kronecker_design(ia_rows: dict) -> None:
    t = _ia(2)
    r = ia_rows
    ev = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"])
    s = np.exp(0.5 * r["X_s"] @ IA_GAMMA)
    vec = IA_THETA.ravel()
    design = t.basis.evaluate(r["y"], r["X"])
    d_design = t.basis.derivative(r["y"], r["X"])
    assert_allclose(ev.h, (design @ vec) * s + r["offset"], rtol=1e-13)
    assert_allclose(ev.h_prime, (d_design @ vec) * s, rtol=1e-13)
    assert ev.dh_dtheta is None
    assert ev.dhprime_dtheta is None


def _fd_jacobian_ia(
    t: InteractionTransformation, rows: dict, attr: str, step: float = 1e-6
) -> np.ndarray:
    """Central differences of ``h`` or ``h'`` in θ (test reference only)."""
    cols = []
    for j in range(t.n_params):
        e = np.zeros(t.n_params)
        e[j] = step
        vals = []
        for sign in (1.0, -1.0):
            tj = InteractionTransformation(
                basis=t.basis, theta=t.theta + sign * e, q_s=t.q_s
            )
            ev = tj.evaluate(rows["y"], rows["X"], rows["X_s"], rows["offset"])
            vals.append(getattr(ev, attr))
        cols.append((vals[0] - vals[1]) / (2.0 * step))
    return np.column_stack(cols)


@pytest.mark.parametrize("q_s", [0, 2])
def test_interaction_jacobians_match_finite_differences(
    q_s: int, ia_rows: dict
) -> None:
    t = _ia(q_s)
    r = {**ia_rows, "X_s": ia_rows["X_s"] if q_s else None}
    ev = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"], jacobian=True)
    assert ev.dh_dtheta is not None
    assert ev.dhprime_dtheta is not None
    assert ev.dh_dtheta.shape == (r["y"].size, t.n_params)
    assert_allclose(ev.dh_dtheta, _fd_jacobian_ia(t, r, "h"), rtol=1e-7, atol=1e-8)
    assert_allclose(
        ev.dhprime_dtheta, _fd_jacobian_ia(t, r, "h_prime"), rtol=1e-7, atol=1e-8
    )
    plain = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"])
    assert_array_equal(ev.h, plain.h)
    assert_array_equal(ev.h_prime, plain.h_prime)


def test_interaction_baseline_derivative_matches_finite_differences(
    ia_rows: dict,
) -> None:
    t = _ia(0)
    y = np.array([1.0, 4.2, 8.5])
    x = ia_rows["X"][:3]
    step = 1e-6
    fd = (t.baseline(y + step, x) - t.baseline(y - step, x)) / (2.0 * step)
    assert_allclose(t.baseline_derivative(y, x), fd, rtol=1e-8)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_interaction_empty_input() -> None:
    t = _ia(2)
    ev = t.evaluate(
        np.empty(0), np.empty(0), np.empty((0, 2)), np.empty(0), jacobian=True
    )
    assert ev.h.shape == ev.h_prime.shape == (0,)
    assert ev.dh_dtheta is not None
    assert ev.dh_dtheta.shape == (0, 14)
    assert ev.dhprime_dtheta is not None
    assert ev.dhprime_dtheta.shape == (0, 14)
    s, m = t.row_terms(np.array([0.5]), np.zeros((1, 2)), None, n_rows=0)
    assert s.shape == m.shape == (0,)
    assert t.baseline(np.empty(0), np.array([0.5])).shape == (0,)


def test_interaction_one_observation(ia_rows: dict) -> None:
    t = _ia(2)
    r = ia_rows
    full = t.evaluate(r["y"], r["X"], r["X_s"], r["offset"])
    one = t.evaluate(r["y"][2:3], r["X"][2:3], r["X_s"][2:3], r["offset"][2:3])
    assert one.h.shape == (1,)
    # Matrix products block differently with one row: rounding differs.
    assert_allclose(one.h, full.h[2:3], rtol=1e-13)
    assert_allclose(one.h_prime, full.h_prime[2:3], rtol=1e-13)


@pytest.mark.parametrize("which", ["X", "X_s", "offset", "all"])
def test_interaction_single_row_broadcasts(ia_rows: dict, which: str) -> None:
    t = _ia(2)
    keys = ["X", "X_s", "offset"] if which == "all" else [which]
    m = ia_rows["y"].size
    single = {
        k: ia_rows[k][1:2] if k in keys else ia_rows[k]
        for k in keys + ["X", "X_s", "offset"]
    }
    tiled = {
        k: np.repeat(ia_rows[k][1:2], m, axis=0) if k in keys else ia_rows[k]
        for k in ["X", "X_s", "offset"]
    }
    got = t.evaluate(
        ia_rows["y"], single["X"], single["X_s"], single["offset"], jacobian=True
    )
    want = t.evaluate(
        ia_rows["y"], tiled["X"], tiled["X_s"], tiled["offset"], jacobian=True
    )
    assert_array_equal(got.h, want.h)
    assert_array_equal(got.h_prime, want.h_prime)
    assert_array_equal(got.dh_dtheta, want.dh_dtheta)
    assert_array_equal(got.dhprime_dtheta, want.dhprime_dtheta)


def test_interaction_column_x_equals_flat_x(ia_rows: dict) -> None:
    t = _ia(0)
    flat = t.evaluate(ia_rows["y"], ia_rows["X"], None, None)
    column = t.evaluate(ia_rows["y"], ia_rows["X"][:, None], None, None)
    assert_array_equal(flat.h, column.h)


def test_interaction_nan_in_y_propagates(ia_rows: dict) -> None:
    t = _ia(2)
    y = ia_rows["y"].copy()
    y[1] = np.nan
    ev = t.evaluate(y, ia_rows["X"], ia_rows["X_s"], ia_rows["offset"], jacobian=True)
    assert np.isnan(ev.h[1])
    assert np.isnan(ev.h_prime[1])
    assert np.all(np.isfinite(np.delete(ev.h, 1)))
    assert ev.dh_dtheta is not None
    assert np.all(np.isnan(ev.dh_dtheta[1, :12]))
    assert np.all(np.isfinite(np.delete(ev.dh_dtheta, 1, axis=0)))


def test_interaction_large_scaling_stays_finite() -> None:
    t = _ia(2)
    ev = t.evaluate(
        np.array([2.0, 8.0]),
        np.array([0.5, 0.5]),
        np.array([[600.0, 0.0], [-600.0, 0.0]]),
        None,
    )
    g = t.baseline(np.array([2.0, 8.0]), np.array([0.5]))
    s = np.exp(0.5 * 0.45 * np.array([600.0, -600.0]))
    assert_allclose(ev.h, g * s, rtol=1e-13)
    assert np.all(ev.h_prime > 0)


def test_row_baseline_leaves_the_global_cache_untouched() -> None:
    t = _ia(0)
    rb = t.row_baseline(np.array([0.5, 1.5]))
    _clear_bernstein_assembled_cache()
    try:
        rb(np.array([2.0, 7.0]))
        assert len(_bernstein_assembled_cache) == 0
    finally:
        _clear_bernstein_assembled_cache()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_interaction_missing_x_raises(ia_rows: dict) -> None:
    t = _ia(0)
    with pytest.raises(ValueError, match=r"^X must be provided.*\(m,\) or \(m, 1\)"):
        t.evaluate(ia_rows["y"], None, None, None)
    with pytest.raises(ValueError, match=r"^X must be provided"):
        t.row_terms(None, None, None)
    with pytest.raises(ValueError, match=r"^X must be provided"):
        t.baseline(ia_rows["y"], None)


@pytest.mark.parametrize("shape", [(6, 2), (6, 1, 1), ()])
def test_interaction_x_shape_raises(ia_rows: dict, shape: tuple[int, ...]) -> None:
    t = _ia(0)
    with pytest.raises(ValueError, match=r"^X must have shape \(m,\) or \(m, 1\)"):
        t.evaluate(ia_rows["y"], np.zeros(shape), None, None)


def test_interaction_x_scale_errors(ia_rows: dict) -> None:
    r = ia_rows
    with pytest.raises(ValueError, match=r"^X_scale must be None"):
        _ia(0).evaluate(r["y"], r["X"], r["X_s"], None)
    with pytest.raises(ValueError, match=r"^X_scale must be provided"):
        _ia(2).evaluate(r["y"], r["X"], None, None)
    with pytest.raises(ValueError, match=r"^X_scale must have shape \(m, 2\)"):
        _ia(2).evaluate(r["y"], r["X"], np.ones((6, 3)), None)


def test_interaction_row_count_mismatch_raises(ia_rows: dict) -> None:
    t = _ia(2)
    r = ia_rows
    with pytest.raises(ValueError, match=r"^X has 3 rows, expected 1 or 6"):
        t.evaluate(r["y"], r["X"][:3], r["X_s"], None)
    with pytest.raises(ValueError, match=r"^X_scale has 2 rows, expected 1 or 6"):
        t.evaluate(r["y"], r["X"], r["X_s"][:2], None)
    with pytest.raises(ValueError, match=r"^offset has 4 rows, expected 1 or 6"):
        t.evaluate(r["y"], r["X"], r["X_s"], r["offset"][:4])
    with pytest.raises(ValueError, match=r"^X has 6 rows, expected 1 or 2"):
        t.row_baseline(r["X"], n_rows=2)


def test_interaction_errors_use_caller_names(ia_rows: dict) -> None:
    t = _ia(2)
    names = ArgNames(y="y_new", X="X_new", X_scale="X_scale_new", offset="off_new")
    r = ia_rows
    with pytest.raises(ValueError, match=r"^X_new must be provided"):
        t.evaluate(r["y"], None, r["X_s"], None, names=names)
    with pytest.raises(
        ValueError, match=r"^X_scale_new has 2 rows, .* the 6 values of y_new\.$"
    ):
        t.evaluate(r["y"], r["X"], r["X_s"][:2], None, names=names)
    with pytest.raises(ValueError, match=r"^off_new must be finite"):
        t.evaluate(r["y"], r["X"], r["X_s"], np.full(6, np.nan), names=names)


@pytest.mark.parametrize("which", ["y", "X"])
def test_interaction_outside_support_raises(ia_rows: dict, which: str) -> None:
    t = _ia(0)
    y = np.array([11.0]) if which == "y" else np.array([5.0])
    x = np.array([3.0]) if which == "X" else np.array([0.5])
    with pytest.raises(ValueError, match="outside support"):
        t.evaluate(y, x, None, None)
