"""Prediction contraction parity and allocation regression for issue #218."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mltpy import ConditionalTransformationModel, InteractionBasis
from mltpy.basis import (
    BasisLike,
    BernsteinBasis,
    InterceptBasis,
    LegendreBasis,
    LogBasis,
    LogBernsteinBasis,
    OneHotBasis,
    OrdinalBasis,
    PolynomialBasis,
    XBasisLike,
)
from mltpy.likelihood import InfeasibleParameterError, _get_dist
from mltpy.model import _VALID_WHAT, _apply_what

WHAT = sorted(set(_VALID_WHAT) - {"quantile"})
SUPPORT = (0.1, 5.0)


@pytest.mark.parametrize(
    "y_basis",
    [
        BernsteinBasis(6, SUPPORT),
        LogBernsteinBasis(6, SUPPORT),
        PolynomialBasis(1, SUPPORT),
        LegendreBasis(1, SUPPORT),
        LogBasis(SUPPORT),
    ],
    ids=["bernstein", "logbernstein", "polynomial", "legendre", "log"],
)
@pytest.mark.parametrize(
    "x_basis",
    [
        BernsteinBasis(3, (0.0, 1.0)),
        OneHotBasis(4),
        OrdinalBasis(5),
        InterceptBasis((0.0, 1.0)),
    ],
    ids=["bernstein", "onehot", "ordinal", "intercept"],
)
@pytest.mark.parametrize(
    "distribution,scaled",
    [(d, s) for d in ("normal", "logistic", "min_extreme_value") for s in (False, True)]
    + [("exponential", False)],
)
@pytest.mark.parametrize("n", [0, 1, 29])
def test_predictions_match_tensor_product(
    y_basis: BasisLike,
    x_basis: XBasisLike,
    distribution: str,
    scaled: bool,
    n: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise all outputs, endpoints, empty/single rows and C-order layout."""
    basis = InteractionBasis(y_basis, x_basis)
    rng = np.random.default_rng(218)
    y = np.linspace(*SUPPORT, n)
    x = rng.uniform(size=n)
    if isinstance(x_basis, (OneHotBasis, OrdinalBasis)):
        x = np.arange(n) % basis.n_x_params
        if isinstance(x_basis, OrdinalBasis):
            x = x + 1
    p, q = basis.n_y_params, basis.n_x_params
    theta = np.linspace(-2.0, 3.0, p)[:, None] + rng.uniform(-0.2, 0.2, (p, q))
    if isinstance(y_basis, LogBasis):
        theta = np.abs(theta)
    # Exponential predictions stay on support here; warning cases have a test below.
    if distribution == "exponential":
        theta = np.abs(theta) + 4.0
        theta.sort(axis=0)
    X_scale = rng.normal(size=(n, 2)) if scaled else None
    model = ConditionalTransformationModel(
        basis=basis, base_distribution=distribution, scaling=X_scale
    )
    model.theta_ = np.r_[theta.ravel(), [0.2, -0.3]] if scaled else theta.ravel()
    model.is_fitted_ = True
    offset = rng.uniform(-0.1, 0.1, n)
    if distribution == "exponential" and isinstance(y_basis, (LogBasis, LegendreBasis)):
        offset += 20.0
    h = basis.evaluate(y, x) @ theta.ravel()
    hp = basis.derivative(y, x) @ theta.ravel()
    if scaled:
        scale = np.exp(0.5 * (X_scale @ model.theta_[basis.n_params :]))
        h, hp = h * scale, hp * scale
    h += offset

    def no_tensor_product(*args: object, **kwargs: object) -> None:
        pytest.fail("prediction must not construct the response tensor-product design")

    monkeypatch.setattr(InteractionBasis, "derivative", no_tensor_product)
    if distribution != "exponential":
        monkeypatch.setattr(InteractionBasis, "evaluate", no_tensor_product)
    for what in WHAT:
        expected = _apply_what(what, h, hp, _get_dist(distribution))
        actual = model.predict(
            y[:, None],
            X_new=x[:, None],
            X_scale_new=X_scale,
            offset_new=offset,
            what=what,
        )
        assert actual.shape == (n,)
        assert actual.dtype == np.float64
        assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("distribution", ["normal", "logistic", "min_extreme_value"])
def test_tail_predictions_match_tensor_product(distribution: str) -> None:
    basis = InteractionBasis(
        BernsteinBasis(6, (0.0, 1.0)), BernsteinBasis(3, (0.0, 1.0))
    )
    model = ConditionalTransformationModel(basis, base_distribution=distribution)
    model.theta_ = (np.linspace(-40.0, 40.0, 7)[:, None] + np.arange(4) / 3).ravel()
    model.is_fitted_ = True
    y = np.array([0.0, 1e-10, 0.2, 0.5, 0.8, 1 - 1e-10, 1.0])
    x = np.linspace(0.0, 1.0, len(y))
    h = basis.evaluate(y, x) @ model.theta_
    hp = basis.derivative(y, x) @ model.theta_
    with np.errstate(over="ignore", divide="ignore"):
        for what in WHAT:
            expected = _apply_what(what, h, hp, _get_dist(distribution))
            actual = model.predict(y, X_new=x, what=what)
            assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("what", WHAT)
def test_exponential_support_warning_and_raw_values(what: str) -> None:
    basis = InteractionBasis(
        BernsteinBasis(2, (0.0, 1.0)), BernsteinBasis(3, (0.0, 1.0))
    )
    model = ConditionalTransformationModel(basis, base_distribution="exponential")
    model.theta_ = (np.array([0.1, -1.0, -1.0, 0.1]) + np.arange(3)[:, None]).ravel()
    model.is_fitted_ = True
    x = np.array([0.0, 0.5, 1.0])
    y = np.array([0.0, 0.01, 0.0])
    offset = np.array([-0.2, 0.0, 0.0])
    h = basis.evaluate(y, x) @ model.theta_ + offset
    hp = basis.derivative(y, x) @ model.theta_
    with pytest.warns(UserWarning, match=r"2 row\(s\) \[0, 1\].*unclamped"):
        actual = model.predict(y, X_new=x, offset_new=offset, what=what)
    expected = _apply_what(what, h, hp, _get_dist("exponential"))
    assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("label", ["normal", "logistic"])
@pytest.mark.parametrize(
    "what,suffix",
    [
        ("distribution", "cdf"),
        ("density", "pdf"),
        ("survivor", "survivor"),
        ("hazard", "hazard"),
    ],
)
def test_predictions_at_r_coefficients(label: str, what: str, suffix: str) -> None:
    ref = Path(__file__).resolve().parents[1] / "reference"
    support = tuple(np.loadtxt(ref / "interaction_bs_bs_y_support.txt"))
    basis = InteractionBasis(BernsteinBasis(2, support), BernsteinBasis(2, (0.0, 1.0)))
    model = ConditionalTransformationModel(basis, base_distribution=label)
    # R varies the y-index fastest; mltpy stores the x-index fastest.
    model.theta_ = (
        np.loadtxt(ref / f"interaction_bs_bs_{label}_theta.txt").reshape(3, 3).T.ravel()
    )
    model.is_fitted_ = True
    y, x = np.meshgrid(
        np.loadtxt(ref / "interaction_bs_bs_y_grid.txt"),
        np.loadtxt(ref / "interaction_bs_bs_x_grid.txt"),
    )
    expected = np.loadtxt(ref / f"interaction_bs_bs_{label}_{suffix}.txt")
    assert_allclose(
        model.predict(y.ravel(), X_new=x.ravel(), what=what),
        expected,
        rtol=1e-6,
        atol=1e-10,
    )


@pytest.mark.parametrize("what", ["density", "logdensity", "hazard", "loghazard"])
def test_nonpositive_derivative_still_raises(what: str) -> None:
    basis = InteractionBasis(BernsteinBasis(1, (0.0, 1.0)), OneHotBasis(2))
    model = ConditionalTransformationModel(basis)
    model.theta_ = np.zeros(4)
    model.is_fitted_ = True
    with pytest.raises(InfeasibleParameterError, match="non-monotone"):
        model.predict(np.array([0.5]), X_new=np.array([0.0]), what=what)


@pytest.mark.parametrize("what", ["distribution", "density"])
@pytest.mark.parametrize(
    "inputs,error",
    [
        ({"X_new": None}, r"^X_new must be provided"),
        ({"X_new": np.zeros(3)}, r"^X_new has 3 rows, .*the 2 values of y_new\.$"),
        ({"X_new": np.zeros((2, 2))}, r"^X_new must have shape \(m,\) or \(m, 1\)"),
        ({"X_new": np.array([-0.1, 0.5])}, "outside support"),
        ({"y_new": np.array([-0.1, 0.5])}, "outside support"),
        ({"y_new": np.array([np.inf, 0.5])}, "outside support"),
        ({"offset_new": np.zeros(3)}, r"^offset_new has 3 rows"),
        ({"offset_new": np.array([np.nan, 0.0])}, r"^offset_new must be finite"),
        ({"X_scale_new": np.ones((2, 1))}, r"^X_scale_new must be None"),
    ],
)
def test_invalid_prediction_inputs(inputs: dict, error: str, what: str) -> None:
    basis = InteractionBasis(
        BernsteinBasis(2, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
    )
    model = ConditionalTransformationModel(basis)
    model.theta_ = np.repeat([-1.0, 0.0, 1.0], 2)
    model.is_fitted_ = True
    kwargs = {
        "y_new": np.array([0.25, 0.75]),
        "X_new": np.array([0.25, 0.75]),
        "what": what,
    }
    kwargs.update(inputs)
    with pytest.raises(ValueError, match=error):
        model.predict(**kwargs)


@pytest.mark.parametrize("what", ["distribution", "density", "quantile", "trafo"])
@pytest.mark.parametrize("which", ["X_new", "X_scale_new", "offset_new"])
def test_single_row_broadcasts(what: str, which: str) -> None:
    """A single row of X_new, X_scale_new or offset_new broadcasts against
    y_new, as on the shift path (#320)."""
    basis = InteractionBasis(
        BernsteinBasis(2, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
    )
    model = ConditionalTransformationModel(basis, scaling=np.zeros((1, 1)))
    model.theta_ = np.concatenate([np.repeat([-1.0, 0.0, 1.0], 2), [-0.4]])
    model.is_fitted_ = True
    y = np.array([0.2, 0.5, 0.8])
    full = {
        "X_new": np.array([0.3, 0.3, 0.3]),
        "X_scale_new": np.full((3, 1), -0.7),
        "offset_new": np.full(3, 0.1),
    }
    single = {**full, which: full[which][:1]}
    assert_array_equal(
        model.predict(y, what=what, **single), model.predict(y, what=what, **full)
    )
