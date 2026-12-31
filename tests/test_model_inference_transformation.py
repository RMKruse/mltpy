"""``residuals``, ``confband`` and ``simulate`` through the fitted-transformation
module (#319).

``residuals`` (Cox-Snell and deviance) evaluates ``h`` with
:meth:`mltpy._transformation.ShiftTransformation.evaluate`, and ``confband``
takes ``∂h/∂θ`` and ``∂h'/∂θ`` from it instead of building its own Jacobian.
``simulate`` already inverts through ``predict(what="quantile")`` (#318).
The old paths are reproduced here (``_old_cox_snell``, ``_old_confband``, the
pre-#319 code) and compared on scaled and unscaled fits, with and without
shift covariates, with offsets, on censored and truncated fits, and on
``Survreg``'s ``LogBernsteinBasis``.  Residuals are equal bit for bit; the
band's Jacobian is the same chain rule with the products grouped differently,
so it is compared at ``rtol=1e-12``.
"""

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

import mltpy._transformation as transformation_mod
from mltpy import MLT, Survreg
from mltpy.likelihood import (
    _get_dist,
    _log_tail_weight,
    _neg_score,
    _tail_curvature,
    _tail_weight,
)
from mltpy.model import _SIMULATE_U_EPS, ConditionalTransformationModel
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData, CensoringType

N = 60
CONFBAND_WHATS = ["trafo", "distribution", "survivor", "density", "hazard"]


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
    offset = np.linspace(-0.2, 0.2, N)
    if case == "baseline":
        return MLT(order=4, optimizer_config=cfg).fit(d["y"]), False, False
    if case == "shift":
        return MLT(order=4, optimizer_config=cfg).fit(d["y"], d["X"]), True, False
    if case == "shift_offset":
        m = MLT(order=4, optimizer_config=cfg).fit(d["y"], d["X"], offset=offset)
        return m, True, False
    if case == "scale":
        m = MLT(order=4, optimizer_config=cfg, scaling=d["Z"]).fit(d["y"])
        return m, False, True
    if case == "shift_scale_offset":
        m = MLT(order=4, optimizer_config=cfg, scaling=d["Z"])
        return m.fit(d["y"], d["X"], offset=offset), True, True
    if case == "right_censored":
        cens = np.arange(N) % 4 == 0
        y = CensoredData.right_censored(d["y"], cens)
        m = MLT(order=4, censoring=CensoringType.RIGHT, optimizer_config=cfg)
        return m.fit(y, d["X"]), True, False
    if case == "interval":
        y = CensoredData.interval_censored(
            np.maximum(d["y"] - 0.01, 0.0), np.minimum(d["y"] + 0.01, 1.0)
        )
        m = MLT(order=4, censoring=CensoringType.INTERVAL, optimizer_config=cfg)
        return m.fit(y, d["X"]), True, False
    if case == "truncated":
        y = CensoredData.left_truncated(d["y"], np.full(N, 0.01))
        return MLT(order=4, optimizer_config=cfg).fit(y, d["X"]), True, False
    if case == "survreg":
        t = 0.5 + 3.0 * d["y"]
        y = CensoredData.right_censored(t, np.arange(N) % 5 == 0)
        m = Survreg(support=(0.5, 3.5), distribution="weibull", order=3)
        return m.fit(y, d["X"]), True, False
    raise AssertionError(case)


CASES = [
    "baseline",
    "shift",
    "shift_offset",
    "scale",
    "shift_scale_offset",
    "right_censored",
    "interval",
    "truncated",
    "survreg",
]


@pytest.fixture(scope="module", params=CASES)
def fitted(request: pytest.FixtureRequest) -> tuple[Any, bool, bool]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(request.param)


def _blocks(model: Any) -> tuple[np.ndarray, Any, Any, int, int, int]:
    theta = model.theta_
    p = model.basis.order + 1
    q_s = 0 if model.scaling is None else model.scaling.shape[1]
    q_d = theta.size - p - q_s
    beta = theta[p : p + q_d] if q_d > 0 else None
    gamma = theta[p + q_d :] if q_s > 0 else None
    return theta[:p], beta, gamma, p, q_d, q_s


# ---------------------------------------------------------------------------
# residuals
# ---------------------------------------------------------------------------


def _old_cox_snell(model: Any) -> np.ndarray:
    """The pre-#319 ``-log S(y|x)`` of ``residuals(type="cox-snell")``."""
    theta_b, beta, gamma, *_ = _blocks(model)
    y_eval = model._cox_snell_eval_points()
    h = model.basis.evaluate(y_eval) @ theta_b
    if gamma is not None:
        h = h * np.exp(0.5 * (model.scaling @ gamma))
    if beta is not None:
        h = h + model._X_train_ @ beta
    if model._offset_train_ is not None:
        h = h + model._offset_train_
    return -_get_dist(model.base_distribution).logsf(h)


def test_cox_snell_and_deviance_match_old_path(
    fitted: tuple[Any, bool, bool],
) -> None:
    model, _, _ = fitted
    r = _old_cox_snell(model)
    assert_array_equal(model.residuals("cox-snell"), r)
    r_safe = np.clip(r, np.finfo(float).tiny, None)
    dev = np.sign(r - 1.0) * np.sqrt(2.0 * np.abs(r - np.log(r_safe) - 1.0))
    assert_array_equal(model.residuals("deviance"), dev)


@pytest.mark.parametrize("type_", ["cox-snell", "deviance"])
def test_residuals_evaluate_through_the_module(
    type_: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, _, _ = _fit("shift_scale_offset")
    calls: list[bool] = []
    original = transformation_mod.ShiftTransformation.evaluate

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(bool(kwargs.get("jacobian", False)))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(transformation_mod.ShiftTransformation, "evaluate", spy)
    model.residuals(type_)
    assert calls == [False]


# ---------------------------------------------------------------------------
# confband
# ---------------------------------------------------------------------------


def _old_confband(
    model: Any,
    y: np.ndarray,
    x_row: np.ndarray | None,
    xs_row: np.ndarray | None,
    offset: np.ndarray | None,
    what: str,
) -> np.ndarray:
    """The pre-#319 ``confband`` after validation, with its own Jacobian."""
    theta_b, beta, gamma, p, q_d, q_s = _blocks(model)
    s = float(np.exp(0.5 * (xs_row @ gamma))) if xs_row is not None else 1.0
    V = model._vcov("active")
    B = model.basis.evaluate(y)
    D = model.basis.derivative(y, order=1)
    h0, hp0 = B @ theta_b, D @ theta_b
    h, hp = h0 * s, hp0 * s
    if x_row is not None:
        h = h + float(x_row @ beta)
    if offset is not None:
        h = h + offset
    dist = _get_dist(model.base_distribution)
    J = np.empty((y.size, p + q_d + q_s))
    if what in ("trafo", "distribution", "survivor"):
        J[:, :p] = s * B
        if x_row is not None:
            J[:, p : p + q_d] = x_row[None, :]
        if xs_row is not None:
            J[:, p + q_d :] = (0.5 * s * h0)[:, None] * xs_row[None, :]
        eta = h
    else:
        coeff = -_neg_score(h, dist)
        if what == "hazard":
            lam = _tail_weight(h, dist, survival=True)
            coeff = np.ones_like(h) if dist.kind == "min_extreme_value" else coeff + lam
            if dist.kind == "normal":
                up = h >= 0
                coeff[up] = (
                    _tail_curvature(h[up], dist, lam[up], survival=True) / lam[up]
                )
        J[:, :p] = coeff[:, None] * (s * B) + D / hp0[:, None]
        if x_row is not None:
            J[:, p : p + q_d] = coeff[:, None] * x_row[None, :]
        if xs_row is not None:
            J[:, p + q_d :] = (0.5 * (coeff * h0 * s + 1.0))[:, None] * xs_row[None, :]
        if what == "density":
            eta = dist.logpdf(h) + np.log(hp)
        else:
            eta = _log_tail_weight(h, dist, survival=True) + np.log(hp)
    se = np.sqrt(np.einsum("ij,jk,ik->i", J, V, J))
    z = float(norm.ppf(0.975))
    lo, hi = eta - z * se, eta + z * se
    if what == "trafo":
        return np.column_stack((eta, lo, hi))
    if what == "distribution":
        return np.column_stack((dist.cdf(h), dist.cdf(lo), dist.cdf(hi)))
    if what == "survivor":
        return np.column_stack((dist.sf(h), dist.sf(hi), dist.sf(lo)))
    return np.column_stack((np.exp(eta), np.exp(lo), np.exp(hi)))


def _outcome(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    """``fn``'s result, or ``None`` and its exception's type and message."""
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:  # compared, not silenced
        return None, f"{type(exc).__name__}: {exc}"


def _grid(model: Any, m: int = 9) -> np.ndarray:
    lo, hi = model.basis.support
    return np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), m)


@pytest.mark.parametrize("with_offset", [False, True], ids=["no_offset", "offset"])
@pytest.mark.parametrize("what", CONFBAND_WHATS)
def test_confband_matches_old_path(
    fitted: tuple[Any, bool, bool], what: str, with_offset: bool
) -> None:
    model, has_x, has_s = fitted
    y = _grid(model)
    x_row = np.array([0.3, -0.4]) if has_x else None
    xs_row = np.array([0.5]) if has_s else None
    offset = np.linspace(-0.1, 0.1, y.size) if with_offset else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want, want_err = _outcome(_old_confband, model, y, x_row, xs_row, offset, what)
        got, got_err = _outcome(
            model.confband,
            y,
            X=x_row,
            what=what,
            offset=offset,
            X_scale=xs_row,
            level=0.95,
        )
    # The truncated fit's covariance is refused (R's rule) on both paths alike.
    assert got_err == want_err
    if want is not None:
        assert_allclose(got, want, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("what", CONFBAND_WHATS)
def test_confband_takes_its_jacobian_from_the_module(
    what: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, _, _ = _fit("shift_scale_offset")
    calls: list[bool] = []
    original = transformation_mod.ShiftTransformation.evaluate

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(bool(kwargs.get("jacobian", False)))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(transformation_mod.ShiftTransformation, "evaluate", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.confband(
            _grid(model), X=np.array([0.1, 0.2]), X_scale=np.array([0.3]), what=what
        )
    assert calls == [True]


def test_confband_bad_offset_length_raises() -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match="offset"):
        model.confband(_grid(model, 4), X=np.zeros(2), offset=np.zeros(3))


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["baseline", "shift_scale_offset", "right_censored"])
def test_simulate_draws_predict_quantiles_of_the_seeded_uniforms(case: str) -> None:
    model, has_x, has_s = _fit(case)
    n = 6
    rng = np.random.default_rng(11)
    X = rng.normal(scale=0.5, size=(n, 2)) if has_x else None
    Xs = rng.normal(size=(n, 1)) if has_s else None
    u = np.clip(
        np.random.default_rng(3).uniform(size=n),
        _SIMULATE_U_EPS,
        1.0 - _SIMULATE_U_EPS,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = model.predict(u, X_new=X, X_scale_new=Xs, what="quantile")
        got = model.simulate(n, X=X, random_state=3, X_scale=Xs)
    assert_array_equal(got, want)


def test_simulate_x_scale_on_fit_without_scaling_raises() -> None:
    model, _, _ = _fit("baseline")
    with pytest.raises(ValueError, match=r"^X_scale_new must be None"):
        model.simulate(3, X_scale=np.ones((3, 1)), random_state=0)


def test_confband_refuses_an_evaluation_without_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, _ = _fit("shift")
    original = transformation_mod.ShiftTransformation.evaluate

    def no_jacobian(self: Any, *args: Any, **kwargs: Any) -> Any:
        ev = original(self, *args, **kwargs)
        return transformation_mod.Evaluation(h=ev.h, h_prime=ev.h_prime)

    monkeypatch.setattr(transformation_mod.ShiftTransformation, "evaluate", no_jacobian)
    with pytest.raises(RuntimeError, match="dh_dtheta"):
        model.confband(_grid(model, 3), X=np.zeros(2))
