"""``predict`` on the shift layout through the fitted-transformation module.

#317 routes every non-quantile ``what`` of the shift path through
:class:`mltpy._transformation.ShiftTransformation`.  On valid input the
results must equal the old path's bit for bit, reproduced here as
``_old_predict`` (the pre-#317 code of ``predict``), on scaled and unscaled
fits, with and without shift covariates (``q_d = 0`` and ``q_s = 0``), with
offsets, on censored and truncated fits, and on ``Survreg``'s
``LogBernsteinBasis``.  Invalid ``X_new``, which the old path accepted
silently or failed on with a raw numpy error, now raises a ``ValueError``
naming ``X_new``.
"""

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from mltpy import MLT, Survreg
from mltpy._transformation import InteractionTransformation
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import _get_dist
from mltpy.model import _VALID_WHAT, ConditionalTransformationModel, _apply_what
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData, CensoringType

WHATS = sorted(w for w in _VALID_WHAT if w != "quantile")
N = 60


def _old_predict(
    model: ConditionalTransformationModel,
    y: np.ndarray,
    X: np.ndarray | None,
    what: str,
    offset: np.ndarray | None,
    X_scale: np.ndarray | None,
) -> np.ndarray:
    """The pre-#317 non-quantile shift path of ``predict`` on valid input."""
    theta = model.theta_
    p = model.basis.order + 1
    q_s = 0 if model.scaling is None else model.scaling.shape[1]
    q_d = theta.size - p - q_s
    theta_b = theta[:p]
    beta = theta[p : p + q_d] if q_d > 0 else None
    gamma = theta[p + q_d :] if q_s > 0 else None
    B = model.basis.evaluate(y)
    D = model.basis.derivative(y, order=1)
    h = B @ theta_b
    hp = D @ theta_b
    if gamma is not None:
        f = np.exp(0.5 * (X_scale @ gamma))
        h = h * f
        hp = hp * f
    if X is not None and beta is not None:
        h = h + X @ beta
    if offset is not None:
        h = h + offset
    return _apply_what(what, h, hp, _get_dist(model.base_distribution))


def _data(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 2))
    Z = rng.normal(size=(N, 1))
    y = np.clip(
        0.5
        + 0.1 * (X @ [1.0, -0.5])
        + 0.1 * np.exp(0.2 * Z[:, 0]) * rng.normal(size=N),
        0.02,
        0.98,
    )
    return {"y": y, "X": X, "Z": Z}


def _fit(case: str) -> tuple[ConditionalTransformationModel, bool, bool]:
    """A fitted model, and whether it has shift and scaling blocks."""
    d = _data(1)
    cfg = OptimizerConfig(random_state=0)
    if case == "baseline":
        return MLT(order=4, optimizer_config=cfg).fit(d["y"]), False, False
    if case == "shift":
        return MLT(order=4, optimizer_config=cfg).fit(d["y"], d["X"]), True, False
    if case == "scale":
        m = MLT(order=4, optimizer_config=cfg, scaling=d["Z"]).fit(d["y"])
        return m, False, True
    if case == "shift_scale":
        m = MLT(order=4, optimizer_config=cfg, scaling=d["Z"]).fit(d["y"], d["X"])
        return m, True, True
    if case == "right_censored":
        cens = np.arange(N) % 4 == 0
        y = CensoredData.right_censored(d["y"], cens)
        m = MLT(order=4, censoring=CensoringType.RIGHT, optimizer_config=cfg)
        return m.fit(y, d["X"]), True, False
    if case == "truncated":
        y = CensoredData.left_truncated(d["y"], np.full(N, 0.01))
        m = MLT(order=4, optimizer_config=OptimizerConfig(random_state=0))
        return m.fit(y, d["X"]), True, False
    if case == "exponential":
        m = MLT(order=3, base_distribution="exponential", optimizer_config=cfg)
        return m.fit(d["y"], d["X"]), True, False
    if case == "survreg":
        t = 0.5 + 3.0 * d["y"]
        y = CensoredData.right_censored(t, np.arange(N) % 5 == 0)
        m = Survreg(support=(0.5, 3.5), distribution="weibull", order=3)
        return m.fit(y, d["X"]), True, False
    raise AssertionError(case)


CASES = [
    "baseline",
    "shift",
    "scale",
    "shift_scale",
    "right_censored",
    "truncated",
    "exponential",
    "survreg",
]


@pytest.fixture(scope="module", params=CASES)
def fitted(request: pytest.FixtureRequest) -> tuple[Any, bool, bool]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(request.param)


def _new_rows(model: Any, has_x: bool, has_s: bool, m: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    lo, hi = model.basis.support
    y = np.concatenate([[lo, hi], rng.uniform(lo, hi, m - 2)])
    return {
        "y_new": y,
        "X_new": rng.normal(scale=0.5, size=(m, 2)) if has_x else None,
        "X_scale_new": rng.normal(size=(m, 1)) if has_s else None,
    }


def _outcome(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    """``fn``'s result, or ``None`` and its exception's type and message."""
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:  # compared, not silenced
        return None, f"{type(exc).__name__}: {exc}"


@pytest.mark.parametrize("with_offset", [False, True], ids=["no_offset", "offset"])
def test_predict_matches_old_path(
    fitted: tuple[Any, bool, bool], with_offset: bool
) -> None:
    model, has_x, has_s = fitted
    rows = _new_rows(model, has_x, has_s)
    offset = np.linspace(-0.3, 0.4, rows["y_new"].size) if with_offset else None
    for what in WHATS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want, want_err = _outcome(
                _old_predict,
                model,
                rows["y_new"],
                rows["X_new"],
                what,
                offset,
                rows["X_scale_new"],
            )
            got, got_err = _outcome(model.predict, **rows, what=what, offset_new=offset)
        # A flat end of the fitted basis (h' = 0 at a support end) refuses
        # the density-scale targets on both paths alike.
        assert got_err == want_err, what
        assert_array_equal(got, want, err_msg=what)


def test_single_row_x_new_matches_old_broadcast() -> None:
    """One row of ``X_new`` broadcast against ``m`` responses, as before."""
    model, _, _ = _fit("shift")
    y = np.linspace(0.05, 0.95, 5)
    X1 = np.array([[0.3, -0.2]])
    got = model.predict(y, X1, what="trafo")
    want = _old_predict(model, y, X1, "trafo", None, None)
    assert_array_equal(got, want)


def _old_h_at_lower_end(model: Any, X: np.ndarray, offset: np.ndarray) -> np.ndarray:
    p = model.basis.order + 1
    h_a = np.full(X.shape[0], model.theta_[0]) + X @ model.theta_[p:]
    return h_a + offset


def test_exponential_support_warning_matches_old_rows() -> None:
    model, _, _ = _fit("exponential")
    sign = np.sign(model.theta_[model.basis.order + 1 :])
    X = np.array([[0.0, 0.0], -40.0 * sign, 40.0 * sign, [0.1, 0.2]])
    offset = np.array([0.0, 0.0, 0.0, -1e3])
    h_a = _old_h_at_lower_end(model, X, offset)
    bad = np.flatnonzero(h_a < -1e-8)
    assert bad.size > 0
    y = np.full(4, 0.5)
    with pytest.warns(UserWarning, match=r"h\(a\|x\) < 0") as rec:
        model.predict(y, X, offset_new=offset)
    msg = str(rec[0].message)
    assert f"at {bad.size} row(s) [{', '.join(map(str, bad))}]" in msg
    assert f"{float(np.min(h_a[bad])):.4g}" in msg


def test_exponential_without_covariates_warns_on_every_row() -> None:
    d = _data(2)
    model = MLT(
        order=3,
        base_distribution="exponential",
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(d["y"])
    with pytest.warns(UserWarning, match=r"at 3 row\(s\) \[0, 1, 2\]"):
        model.predict(np.full(3, 0.5), offset_new=np.full(3, -1e3))


# ---------------------------------------------------------------------------
# Invalid X_new (#317): each case now raises a ValueError naming X_new
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("what", ["trafo", "distribution", "logdensity"])
def test_x_new_omitted_on_fit_with_covariates_raises(what: str) -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match=r"^X_new must be provided.*\(m, 2\).*None"):
        model.predict(np.array([0.2, 0.5]), what=what)


@pytest.mark.parametrize("what", ["trafo", "survivor"])
def test_x_new_on_fit_without_covariates_raises(what: str) -> None:
    model, _, _ = _fit("baseline")
    with pytest.raises(ValueError, match=r"^X_new must be None.*shape \(2, 1\)"):
        model.predict(np.array([0.2, 0.5]), np.ones((2, 1)), what=what)


@pytest.mark.parametrize("shape", [(2, 3), (2, 1), (2,)])
def test_x_new_wrong_column_count_raises(shape: tuple[int, ...]) -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match=r"^X_new must have shape \(m, 2\).*got shape"):
        model.predict(np.array([0.2, 0.5]), np.ones(shape), what="density")


def test_x_new_row_mismatch_raises() -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(
        ValueError, match=r"^X_new has 3 rows, .*the 2 values of y_new\.$"
    ):
        model.predict(np.array([0.2, 0.5]), np.ones((3, 2)), what="density")


# ---------------------------------------------------------------------------
# The model's factory and the _split_fitted_theta wrapper
# ---------------------------------------------------------------------------


def test_transformation_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="theta_"):
        MLT(order=3)._transformation()


def test_transformation_builds_interaction_layout() -> None:
    """The factory builds the interaction adapter (#320); the shift-only
    callers still refuse it."""
    basis = InteractionBasis(
        y_basis=BernsteinBasis(order=2, support=(0.0, 1.0)),
        x_basis=BernsteinBasis(order=1, support=(0.0, 1.0)),
    )
    model = ConditionalTransformationModel(basis=basis)
    model.theta_ = np.arange(6.0)
    t = model._transformation()
    assert isinstance(t, InteractionTransformation)
    assert_array_equal(t.Theta, np.arange(6.0).reshape(3, 2))
    with pytest.raises(NotImplementedError, match="Expected the shift layout"):
        model._split_fitted_theta()


def test_shift_transformation_refuses_a_non_shift_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mltpy.model as model_mod

    model, _, _ = _fit("shift")
    monkeypatch.setattr(model_mod, "fitted_transformation", lambda *a: object())
    with pytest.raises(NotImplementedError, match="Expected the shift layout"):
        model._split_fitted_theta()


def _interaction_model(q_s: int) -> ConditionalTransformationModel:
    basis = InteractionBasis(
        y_basis=BernsteinBasis(order=2, support=(0.0, 1.0)),
        x_basis=BernsteinBasis(order=1, support=(0.0, 1.0)),
    )
    model = ConditionalTransformationModel(
        basis=basis, scaling=np.zeros((1, q_s)) if q_s else None
    )
    model.theta_ = np.arange(6.0 + q_s)
    model.is_fitted_ = True
    return model


@pytest.mark.parametrize("q_s", [0, 2])
def test_interaction_theta_and_gamma_come_from_the_module(q_s: int) -> None:
    """``Theta_`` and ``gamma_`` read the ``[vec_C(Θ) | γ]`` blocks (#320)."""
    model = _interaction_model(q_s)
    Theta = model.Theta_
    assert Theta is not None
    assert_array_equal(Theta, np.arange(6.0).reshape(3, 2))
    assert not Theta.flags.writeable
    if q_s:
        assert_array_equal(model.gamma_, [6.0, 7.0])
        assert not model.gamma_.flags.writeable
    else:
        with pytest.raises(ValueError, match="not fitted with scaling="):
            _ = model.gamma_


def test_interaction_callers_refuse_a_non_interaction_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mltpy.model as model_mod

    model = _interaction_model(0)
    monkeypatch.setattr(model_mod, "fitted_transformation", lambda *a: object())
    with pytest.raises(RuntimeError, match=r"Expected the interaction layout"):
        _ = model.Theta_
    with pytest.raises(RuntimeError, match=r"Expected the interaction layout"):
        model.predict(np.array([0.5]), X_new=np.array([0.5]))


@pytest.mark.parametrize("case", ["baseline", "shift", "scale", "shift_scale"])
def test_split_fitted_theta_contract(case: str) -> None:
    model, has_x, has_s = _fit(case)
    theta_b, beta, gamma, p, q_d, q_s = model._split_fitted_theta()
    assert p == 5
    assert (q_d, q_s) == (2 if has_x else 0, 1 if has_s else 0)
    assert (beta is None) == (not has_x)
    assert (gamma is None) == (not has_s)
    parts = [theta_b] + [b for b in (beta, gamma) if b is not None]
    assert_array_equal(np.concatenate(parts), model.theta_)


# ---------------------------------------------------------------------------
# offset_new and X_scale_new on the shift path (validated by the module)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("what", ["trafo", "logdensity"])
def test_single_row_offset_and_x_scale_broadcast(what: str) -> None:
    model, _, _ = _fit("shift_scale")
    y = np.linspace(0.05, 0.95, 5)
    X = np.linspace(-1.0, 1.0, 10).reshape(5, 2)
    got = model.predict(
        y, X, what=what, offset_new=np.array([0.3]), X_scale_new=np.array([[0.4]])
    )
    want = _old_predict(model, y, X, what, np.full(5, 0.3), np.full((5, 1), 0.4))
    assert_array_equal(got, want)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"offset_new": np.zeros(3)}, r"^offset_new has 3 rows, expected 1 or 2"),
        ({"offset_new": np.zeros((2, 1))}, r"^offset_new must be 1-D"),
        ({"offset_new": np.array([0.0, np.inf])}, r"^offset_new must be finite"),
        ({"X_scale_new": None}, r"^X_scale_new must be provided"),
        ({"X_scale_new": np.ones((3, 1))}, r"^X_scale_new has 3 rows"),
        ({"X_scale_new": np.ones((2, 2))}, r"^X_scale_new must have shape \(m, 1\)"),
    ],
)
def test_bad_offset_or_x_scale_names_the_argument(
    kwargs: dict[str, Any], match: str
) -> None:
    model, _, _ = _fit("scale")
    args: dict[str, Any] = {"X_scale_new": np.ones((2, 1)), **kwargs}
    with pytest.raises(ValueError, match=match):
        model.predict(np.array([0.2, 0.5]), what="distribution", **args)


def test_x_scale_new_on_fit_without_scaling_raises() -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match=r"^X_scale_new must be None"):
        model.predict(np.array([0.2]), np.ones((1, 2)), X_scale_new=np.ones((1, 1)))


def test_exponential_warning_points_at_the_caller() -> None:
    model, _, _ = _fit("exponential")
    with pytest.warns(UserWarning, match=r"h\(a\|x\) < 0") as rec:
        model.predict(np.full(2, 0.5), np.zeros((2, 2)), offset_new=np.full(2, -1e3))
    assert rec[0].filename == __file__
