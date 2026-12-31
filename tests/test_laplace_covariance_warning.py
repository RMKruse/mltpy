"""The covariance of a Laplace kink fit warns once per call (#278).

ADR 0014, Decision 13: on a Laplace fit with a positive-weight exact row,
``−log f(h) = log 2 + |h|`` has no second derivative to contribute, so the
Hessian omits those rows' ``|h|`` terms and the standard errors are not valid.
``vcov()`` and every consumer of the covariance emit one ``UserWarning`` per
call that says so. It is independent of the verdict, and comes in addition to
the unverified-fit warning, R's ridge warning and the refusal, none of which
change. Profile ``confint()`` uses the covariance only as a bracket seed and
does not warn.

``ConvergenceWarning`` is a ``UserWarning``, so the checks select on the text.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from mltpy import (
    MLT,
    BernsteinBasis,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel,
    ConvergenceWarning,
    InteractionBasis,
    NotFittedError,
    OptimizerConfig,
)
from mltpy._covariance import Covariance

LAPLACE = "Laplace fit with exact rows"
RIDGE = "Hessian is not invertible, an approximation is used"
UNVERIFIED = "theta_ is an unverified fit"


def _last(m: Any) -> np.ndarray:
    """A contrast on the last coefficient (β, γ or an entry of Θ)."""
    return np.eye(m.theta_.size)[-1:]


def _confband(m: Any) -> np.ndarray:
    grid = np.linspace(*m.basis.support, 7)
    X_scale = None if m.scaling is None else np.array([0.3])
    return m.confband(grid, X=np.array([0.3, -0.2]), X_scale=X_scale)


# Each public entry point: the method its warning names, and the call.
ENTRY_POINTS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "vcov": ("vcov", lambda m: m.vcov()),
    "standard_errors": ("standard_errors", lambda m: m.standard_errors()),
    "confint": ("confint", lambda m: m.confint()),
    "sandwich_vcov": ("sandwich_vcov", lambda m: m.sandwich_vcov()),
    "sandwich_se": ("sandwich_se", lambda m: m.sandwich_se()),
    "wald_test": ("wald_test", lambda m: m.wald_test(_last(m))),
    "wald_test_sandwich": (
        "wald_test",
        lambda m: m.wald_test(_last(m), vcov="sandwich"),
    ),
    "confband": ("confband", _confband),
}


# ---------------------------------------------------------------------------
# Helpers and designs
# ---------------------------------------------------------------------------


def _record(call: Callable[[], Any]) -> tuple[Any, list[warnings.WarningMessage]]:
    """Run ``call`` and return its value and every warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, caught


def _matching(
    caught: list[warnings.WarningMessage], text: str
) -> list[warnings.WarningMessage]:
    return [w for w in caught if text in str(w.message)]


def _data(n: int = 60) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    rng = np.random.default_rng(278)
    x = rng.normal(size=(n, 2))
    y = np.exp(0.3 * x[:, 0] - 0.2 * x[:, 1] + 0.5 * rng.laplace(size=n))
    return y, x, (0.5 * float(y.min()), 1.05 * float(y.max()))


def _right_censored(y: np.ndarray, censored: np.ndarray) -> CensoredData:
    """Exact rows, and rows right-censored at ``0.9 y`` where ``censored``."""
    return CensoredData(
        exact=np.where(censored, np.nan, y),
        lower=np.where(censored, 0.9 * y, y),
        upper=np.where(censored, np.inf, y),
    )


def _fit(model: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(*args, **kwargs)


def _mlt(base: str = "laplace", **kwargs: Any) -> MLT:
    _, _, support = _data()
    return MLT(
        order=3,
        support=support,
        base_distribution=base,  # type: ignore[arg-type]
        optimizer_config=OptimizerConfig(random_state=0),
        **kwargs,
    )


def _build(design: str) -> Any:
    y, x, support = _data()
    if design == "shift":
        return _fit(_mlt(), y, X=x)
    if design == "mixed":
        cd = _right_censored(y, np.arange(y.size) % 2 == 0)
        return _fit(_mlt(censoring=CensoringType.RIGHT), cd, X=x)
    if design == "scaled":
        return _fit(_mlt(scaling=x[:, :1]), y, X=x)
    xs = np.clip(x[:, :1], -2.9, 2.9)
    basis = InteractionBasis(BernsteinBasis(3, support), BernsteinBasis(1, (-3, 3)))
    return _fit(
        ConditionalTransformationModel(
            basis=basis,
            base_distribution="laplace",
            optimizer_config=OptimizerConfig(random_state=0),
        ),
        y,
        X=xs,
    )


@pytest.fixture(scope="module")
def fits() -> dict[str, Any]:
    """One Laplace kink fit per design; ``mixed`` has right-censored rows too."""
    return {d: _build(d) for d in ("shift", "mixed", "scaled", "interaction")}


def _with_verdict(model: Any, converged: bool) -> Any:
    out = copy.copy(model)
    verdict = "verified" if converged else "inconclusive"
    out.result_ = dataclasses.replace(
        model.result_,
        converged=converged,
        verification={"verdict": verdict, "reason": "set by the test"},
    )
    return out


@contextlib.contextmanager
def _scripted(V: np.ndarray) -> Iterator[None]:
    """The model's covariance is ``V``, refused if its diagonal is negative."""
    result = Covariance(
        matrix=V,
        form="inverse",
        ridge_message=None,
        refused=bool(np.any(np.diag(V) < 0.0)),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("mltpy.model.covariance", lambda *args, **kwargs: result)
        yield


# ---------------------------------------------------------------------------
# One warning per public call
# ---------------------------------------------------------------------------


# confband() does not support InteractionBasis; every other pair is valid.
DESIGN_ENTRIES = [
    (design, entry)
    for design in ("shift", "mixed", "scaled", "interaction")
    for entry in ENTRY_POINTS
    if (design, entry) != ("interaction", "confband")
]


@pytest.mark.parametrize("converged", [True, False], ids=["verified", "unverified"])
@pytest.mark.parametrize(("design", "entry"), DESIGN_ENTRIES)
def test_entry_point_warns_once(
    fits: dict[str, Any], design: str, entry: str, converged: bool
) -> None:
    """Whatever the verdict; the unverified-fit warning keeps its own rule.

    A positive definite covariance replaces the fit's, so that every entry
    point returns a value on every design.
    """
    method, call = ENTRY_POINTS[entry]
    n_par = fits[design].theta_.size
    model = _with_verdict(fits[design], converged)
    with _scripted(np.eye(n_par) / 50.0):
        _, caught = _record(lambda: call(model))

    laplace = _matching(caught, LAPLACE)
    assert len(laplace) == 1
    assert laplace[0].category is UserWarning
    assert laplace[0].filename == __file__
    text = str(laplace[0].message)
    assert f"`{method}`" in text
    assert "not valid" in text
    assert 'confint(type="profile")' in text
    # Profile intervals are not implemented there, and the text says so.
    assert ("InteractionBasis" in text) == (design == "interaction")

    assert len(_matching(caught, UNVERIFIED)) == (0 if converged else 1)
    assert len(caught) == (1 if converged else 2)


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
def test_values_are_the_inverse_hessian(solver: str) -> None:
    """The warning changes no number: ``mixed`` has a regular Hessian, whose
    plain inverse ``vcov()`` returns, as R does."""
    y, x, support = _data()
    model = _fit(
        MLT(
            order=3,
            support=support,
            base_distribution="laplace",
            censoring=CensoringType.RIGHT,
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        ),
        _right_censored(y, np.arange(y.size) % 2 == 0),
        X=x,
    )
    V, caught = _record(model.vcov)
    assert len(_matching(caught, LAPLACE)) == 1
    assert _matching(caught, RIDGE) == []
    np.testing.assert_array_equal(V, np.linalg.inv(model.hessian_))


# ---------------------------------------------------------------------------
# In addition to the ridge warning and the refusal
# ---------------------------------------------------------------------------


def test_comes_in_addition_to_the_ridge_warning(fits: dict[str, Any]) -> None:
    """Exact unscaled data: the Hessian is singular and R's ridge applies."""
    _, caught = _record(fits["shift"].vcov)
    assert len(_matching(caught, LAPLACE)) == 1
    assert len(_matching(caught, RIDGE)) == 1


@pytest.mark.parametrize("entry", list(ENTRY_POINTS))
def test_comes_in_addition_to_the_refusal(fits: dict[str, Any], entry: str) -> None:
    n_par = fits["shift"].theta_.size
    with _scripted(np.diag([-1.0] + [1.0 / 50.0] * (n_par - 1))):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="not positive definite"):
                ENTRY_POINTS[entry][1](fits["shift"])
    assert len(_matching(caught, LAPLACE)) == 1


# ---------------------------------------------------------------------------
# Every warning once per call, at the caller (#323)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("design", "entry"), DESIGN_ENTRIES)
def test_every_warning_once_at_the_caller(
    monkeypatch: pytest.MonkeyPatch, fits: dict[str, Any], design: str, entry: str
) -> None:
    """An unverified fit whose covariance is R's ridge: each public consumer
    emits the unverified-fit warning, this one and R's ridge warning, each
    once and in that order, all attributed to its caller. Each consumer
    reaches the covariance once, straight from its own body."""
    method, call = ENTRY_POINTS[entry]
    model = _with_verdict(fits[design], converged=False)
    ridge = Covariance(
        matrix=np.eye(model.theta_.size) / 50.0,
        form="ridge",
        ridge_message=f"{RIDGE}: scripted",
        refused=False,
    )
    monkeypatch.setattr("mltpy.model.covariance", lambda *args, **kwargs: ridge)
    _, caught = _record(lambda: call(model))

    assert [str(w.message).split(" (", 1)[0] for w in caught] == [
        UNVERIFIED,
        f"theta_ is a {LAPLACE}, whose |h| terms the Hessian omits, so the "
        f"standard errors behind `{method}` are not valid. Use "
        'confint(type="profile"), which does not rely on the Hessian.'
        if design != "interaction"
        else f"theta_ is a {LAPLACE}, whose |h| terms the Hessian omits, so the "
        f"standard errors behind `{method}` are not valid. "
        'confint(type="profile") does not use the Hessian, but it does not '
        "support InteractionBasis models.",
        f"{RIDGE}: scripted",
    ]
    assert f"`{method}` treats it" in str(caught[0].message)
    assert [w.category for w in caught] == [
        ConvergenceWarning,
        UserWarning,
        UserWarning,
    ]
    assert all(w.filename == __file__ for w in caught)


# ---------------------------------------------------------------------------
# Where it does not warn
# ---------------------------------------------------------------------------


def _assert_silent(model: Any) -> None:
    n_par = model.theta_.size
    with _scripted(np.eye(n_par) / 50.0):
        for _, call in ENTRY_POINTS.values():
            _, caught = _record(lambda call=call: call(model))  # type: ignore[misc]
            assert _matching(caught, LAPLACE) == []


def test_profile_confint_does_not_warn(fits: dict[str, Any]) -> None:
    """Over all coefficients, whether or not an inner refit fails."""
    _, caught = _record(lambda: fits["mixed"].confint(type="profile"))
    assert _matching(caught, LAPLACE) == []


def test_censored_only_laplace_fit_does_not_warn() -> None:
    y, x, _ = _data()
    cd = CensoredData(exact=np.full(y.size, np.nan), lower=0.9 * y, upper=1.02 * y)
    _assert_silent(_fit(_mlt(censoring=CensoringType.INTERVAL), cd, X=x))


def test_zero_weight_exact_rows_do_not_warn() -> None:
    """One positive-weight exact row is enough; none is not."""
    y, x, _ = _data()
    exact = np.arange(y.size) < 5
    cd = CensoredData(
        exact=np.where(exact, y, np.nan),
        lower=np.where(exact, y, 0.9 * y),
        upper=np.where(exact, y, 1.02 * y),
    )
    weights = np.where(exact, 0.0, 1.0)
    _assert_silent(
        _fit(_mlt(censoring=CensoringType.INTERVAL), cd, X=x, weights=weights)
    )

    weights[0] = 1.0
    model = _fit(_mlt(censoring=CensoringType.INTERVAL), cd, X=x, weights=weights)
    _, caught = _record(model.vcov)
    assert len(_matching(caught, LAPLACE)) == 1


@pytest.mark.parametrize(
    "base",
    [
        "normal",
        "logistic",
        "min_extreme_value",
        "max_extreme_value",
        "exponential",
        "cauchy",
    ],
)
def test_other_base_distributions_do_not_warn(base: str) -> None:
    y, x, _ = _data()
    _assert_silent(_fit(_mlt(base), y, X=x))


@pytest.mark.parametrize("entry", ["vcov", "confint", "sandwich_se"])
def test_unfitted_model_raises_without_warning(entry: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotFittedError):
            ENTRY_POINTS[entry][1](_mlt())
