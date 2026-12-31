"""``predict(what="quantile")`` on the shift layout through the module (#318).

One routine inverts scaled and unscaled shift fits: it solves
``g(q_i) = (F⁻¹(p_i) − m_i) / s_i`` by bisection, with ``(s, m)`` from
:meth:`mltpy._transformation.ShiftTransformation.row_terms` and the baseline
``g = h_0`` from its ``baseline``; right-censored fits without scaling keep
R ``qmlt``'s grid inversion, which reads ``h_0`` through the module too.

On valid input the quantiles and warnings must equal the old paths' bit for
bit, reproduced here as ``_old_quantile`` (the pre-#318 code of
``_predict_quantile`` and ``_predict_quantile_scaling``), on scaled and
unscaled fits, with and without shift covariates, with offsets, on censored,
truncated and exponential fits and on ``Survreg``'s ``LogBernsteinBasis``.
``X_new``, ``X_scale_new`` and ``offset_new`` are now validated by the
module, as for every other ``what`` since #317: one row broadcasts against
the ``m`` probabilities, and errors name the argument.
"""

import functools
import math
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from mltpy import MLT, Survreg
from mltpy.basis import (
    BernsteinBasis,
    LogBernsteinBasis,
    _bernstein_assembled_cache,
    _clear_bernstein_assembled_cache,
)
from mltpy.likelihood import _get_dist
from mltpy.model import (
    _BRENTQ_EPS,
    _QMLT_GRID_POINTS,
    ConditionalTransformationModel,
    _bisect_quantile,
    _invert_shift_groups,
    _qmlt_grid_cdf,
    _qmlt_inverse_curve,
    _warn_exponential_support,
    _warn_quantile_saturation,
)
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData, CensoringType

N = 60


# ---------------------------------------------------------------------------
# The pre-#318 quantile paths, on valid input
# ---------------------------------------------------------------------------


def _old_grid_baseline(
    basis: BernsteinBasis | LogBernsteinBasis, theta_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    a, b = basis.support
    q_grid = np.linspace(0.0, b, _QMLT_GRID_POINTS, dtype=np.float64)
    h0 = np.empty(_QMLT_GRID_POINTS)
    h0[0] = -np.inf
    positive = q_grid[1:]
    inside = positive >= a
    h_pos = np.empty(positive.size)
    if np.any(inside):
        h_pos[inside] = basis._evaluate_uncached(positive[inside]) @ theta_b
    below = ~inside
    if np.any(below):
        B_a, dB_a = basis.evaluate_with_derivative(np.array([a], dtype=np.float64))
        h_a = float(B_a[0] @ theta_b)
        dh_a = float(dB_a[0] @ theta_b)
        y_below = positive[below]
        h_pos[below] = (
            h_a + a * dh_a * (np.log(y_below) - math.log(a))
            if isinstance(basis, LogBernsteinBasis)
            else h_a + dh_a * (y_below - a)
        )
    h0[1:] = h_pos
    return q_grid, h0


def _old_quantile(
    model: ConditionalTransformationModel,
    probs: np.ndarray,
    X: np.ndarray | None,
    offset: np.ndarray | None,
    X_scale: np.ndarray | None,
) -> np.ndarray:
    """The pre-#318 shift quantile path of ``predict`` on valid input."""
    theta = model.theta_
    p = model.basis.order + 1
    q_s = 0 if model.scaling is None else model.scaling.shape[1]
    q_d = theta.size - p - q_s
    theta_b = theta[:p]
    beta = theta[p : p + q_d]
    gamma = theta[p + q_d :]
    m = probs.size
    f_scale = np.exp(0.5 * (X_scale @ gamma)) if q_s > 0 else None
    xbeta = X @ beta if q_d > 0 else None
    exponential = model.base_distribution == "exponential"
    if exponential:
        h_a = np.full(m, float(theta_b[0]))
        if f_scale is not None:
            h_a = h_a * f_scale
        if xbeta is not None:
            h_a = h_a + xbeta
        if offset is not None:
            h_a = h_a + offset
        _warn_exponential_support(h_a)
    if m == 0:
        return np.empty(0)
    a, b = model.basis.support
    dist = _get_dist(model.base_distribution)
    shift = np.zeros(m) if xbeta is None else xbeta
    if offset is not None:
        shift = shift + offset
    if f_scale is None and model.censoring is CensoringType.RIGHT:
        q_grid, h0 = _old_grid_baseline(model.basis, theta_b)

        def curve(s: float) -> Any:
            return _qmlt_inverse_curve(q_grid, _qmlt_grid_cdf(h0 + s, dist), s)

        out, saturated = _invert_shift_groups(
            probs, shift, curve, float(q_grid[0]), float(q_grid[-1])
        )
        if saturated:
            warnings.warn(
                "predict(what='quantile'): probability target lies outside "
                "the finite R-style inversion grid at one or more points; "
                "returning boundary-saturated quantiles.",
                stacklevel=2,
            )
        return out
    z_min = float(theta_b[0]) + _BRENTQ_EPS
    z_max = float(theta_b[-1]) - _BRENTQ_EPS
    if f_scale is None:
        z_raw = dist.ppf(probs) - shift
        target = "F⁻¹(p) − xβ"
    else:
        z_raw = (dist.ppf(probs) - shift) / f_scale
        target = "(F⁻¹(p) − xβ − offset) / exp(0.5·x_s·γ)"
    _warn_quantile_saturation(
        z_raw,
        z_min,
        z_max,
        target=target,
        bracket="[θ_b[0]+ε, θ_b[-1]−ε]",
        lower_end=a,
        exponential=exponential,
    )
    z = np.clip(z_raw, z_min, z_max)
    evaluate = getattr(model.basis, "_evaluate_uncached", model.basis.evaluate)
    return _bisect_quantile(lambda y: evaluate(y) @ theta_b, z, a, b)


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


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


@functools.cache
def _fit(case: str) -> tuple[ConditionalTransformationModel, bool, bool]:
    """A fitted model, and whether it has shift and scaling blocks."""
    d = _data(1)
    cfg = OptimizerConfig(random_state=0)
    cens = np.arange(N) % 4 == 0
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
        y = CensoredData.right_censored(d["y"], cens)
        m = MLT(order=4, censoring=CensoringType.RIGHT, optimizer_config=cfg)
        return m.fit(y, d["X"]), True, False
    if case == "right_censored_baseline":
        y = CensoredData.right_censored(d["y"], cens)
        m = MLT(order=4, censoring=CensoringType.RIGHT, optimizer_config=cfg)
        return m.fit(y), False, False
    if case == "right_censored_scale":
        # Scaled right-censored fits invert by bisection, not R's grid.
        y = CensoredData.right_censored(d["y"], cens)
        m = MLT(
            order=4,
            censoring=CensoringType.RIGHT,
            optimizer_config=cfg,
            scaling=d["Z"],
        )
        return m.fit(y, d["X"]), True, True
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
    "right_censored_baseline",
    "right_censored_scale",
    "truncated",
    "exponential",
    "survreg",
]


@pytest.fixture(scope="module", params=CASES)
def fitted(request: pytest.FixtureRequest) -> tuple[Any, bool, bool]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(request.param)


def _new_rows(has_x: bool, has_s: bool, m: int = 9) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    # Both tails, so that every fit saturates somewhere and warns.
    probs = np.concatenate([[1e-12, 1e-4, 0.5, 0.9999], rng.uniform(size=m - 4)])
    return {
        "y_new": probs,
        "X_new": rng.normal(scale=0.5, size=(m, 2)) if has_x else None,
        "X_scale_new": rng.normal(size=(m, 1)) if has_s else None,
    }


def _record(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, list[tuple[Any, str]]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [(w.category, str(w.message)) for w in caught]


# ---------------------------------------------------------------------------
# Unchanged values and warnings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_offset", [False, True], ids=["no_offset", "offset"])
def test_quantiles_match_old_path(
    fitted: tuple[Any, bool, bool], with_offset: bool
) -> None:
    model, has_x, has_s = fitted
    rows = _new_rows(has_x, has_s)
    m = rows["y_new"].size
    offset = np.linspace(-0.3, 0.4, m) if with_offset else None
    want, want_warn = _record(
        _old_quantile, model, rows["y_new"], rows["X_new"], offset, rows["X_scale_new"]
    )
    got, got_warn = _record(model.predict, **rows, what="quantile", offset_new=offset)
    assert_array_equal(got, want)
    assert got_warn == want_warn


def test_exponential_support_warning_matches_old_path() -> None:
    model, _, _ = _fit("exponential")
    sign = np.sign(model.theta_[model.basis.order + 1 :])
    X = np.array([[0.0, 0.0], -40.0 * sign, 40.0 * sign, [0.1, 0.2]])
    offset = np.array([0.0, 0.0, 0.0, -1e3])
    probs = np.full(4, 0.5)
    want, want_warn = _record(_old_quantile, model, probs, X, offset, None)
    got, got_warn = _record(model.predict, probs, X, what="quantile", offset_new=offset)
    assert any("h(a|x) < 0" in msg for _, msg in want_warn)
    assert_array_equal(got, want)
    assert got_warn == want_warn


@pytest.mark.parametrize("case", ["shift", "scale", "right_censored"])
def test_empty_probabilities(case: str) -> None:
    model, has_x, has_s = _fit(case)
    out = model.predict(
        np.empty(0),
        np.empty((0, 2)) if has_x else None,
        what="quantile",
        X_scale_new=np.empty((0, 1)) if has_s else None,
    )
    assert out.shape == (0,)
    assert out.dtype == np.float64


@pytest.mark.parametrize("case", ["shift_scale", "right_censored"])
def test_one_probability_is_its_row_of_a_batch(case: str) -> None:
    model, has_x, has_s = _fit(case)
    rows = _new_rows(has_x, has_s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batch = model.predict(**rows, what="quantile")
        for i in (2, 5):
            one = model.predict(
                rows["y_new"][i : i + 1],
                None if rows["X_new"] is None else rows["X_new"][i : i + 1],
                what="quantile",
                X_scale_new=(
                    None
                    if rows["X_scale_new"] is None
                    else rows["X_scale_new"][i : i + 1]
                ),
            )
            assert_array_equal(one, batch[i : i + 1])


def test_bisection_leaves_the_global_cache_empty() -> None:
    """Bisection midpoints are used once: they never enter the shared LRU."""
    model, _, _ = _fit("shift_scale")
    rows = _new_rows(True, True, m=200)
    _clear_bernstein_assembled_cache()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.predict(**rows, what="quantile")
        assert len(_bernstein_assembled_cache) == 0
    finally:
        _clear_bernstein_assembled_cache()


def test_one_routine_for_scaled_and_unscaled_fits() -> None:
    assert not hasattr(ConditionalTransformationModel, "_predict_quantile_scaling")


# ---------------------------------------------------------------------------
# Row inputs validated by the module, as for every other ``what`` (#317)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["X_new", "X_scale_new", "offset_new", "all"])
def test_single_row_broadcasts_against_the_probabilities(which: str) -> None:
    model, _, _ = _fit("shift_scale")
    probs = np.linspace(0.05, 0.95, 5)
    full = {
        "X_new": np.tile([[0.3, -0.2]], (5, 1)),
        "X_scale_new": np.full((5, 1), 0.4),
        "offset_new": np.full(5, 0.1),
    }
    one = dict(full)
    for key in full if which == "all" else (which,):
        one[key] = full[key][:1]
    got = model.predict(probs, what="quantile", **one)
    want = model.predict(probs, what="quantile", **full)
    assert_array_equal(got, want)


def test_x_new_omitted_on_fit_with_covariates_raises() -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match=r"^X_new must be provided.*\(m, 2\).*None"):
        model.predict(np.array([0.2, 0.5]), what="quantile")


@pytest.mark.parametrize("case", ["baseline", "right_censored_baseline"])
def test_x_new_on_fit_without_covariates_raises(case: str) -> None:
    model, _, _ = _fit(case)
    with pytest.raises(ValueError, match=r"^X_new must be None.*shape \(2, 1\)"):
        model.predict(np.array([0.2, 0.5]), np.ones((2, 1)), what="quantile")


@pytest.mark.parametrize("shape", [(2, 3), (2, 1), (2,)])
def test_x_new_wrong_column_count_raises(shape: tuple[int, ...]) -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match=r"^X_new must have shape \(m, 2\).*got shape"):
        model.predict(np.array([0.2, 0.5]), np.ones(shape), what="quantile")


def test_x_new_row_mismatch_raises() -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(
        ValueError, match=r"^X_new has 3 rows, .*the 2 values of y_new\.$"
    ):
        model.predict(np.array([0.2, 0.5]), np.ones((3, 2)), what="quantile")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"offset_new": np.zeros(3)}, r"^offset_new has 3 rows, expected 1 or 2"),
        ({"offset_new": np.zeros((2, 1))}, r"^offset_new must be 1-D"),
        ({"offset_new": np.array([0.0, np.nan])}, r"^offset_new must be finite"),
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
        model.predict(np.array([0.2, 0.5]), what="quantile", **args)


def test_x_scale_new_on_fit_without_scaling_raises() -> None:
    model, _, _ = _fit("shift")
    with pytest.raises(ValueError, match=r"^X_scale_new must be None"):
        model.predict(
            np.array([0.2]),
            np.ones((1, 2)),
            what="quantile",
            X_scale_new=np.ones((1, 1)),
        )


# ---------------------------------------------------------------------------
# Warnings point at the caller of predict()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["shift", "scale"])
def test_saturation_warning_points_at_the_caller(case: str) -> None:
    model, has_x, has_s = _fit(case)
    with pytest.warns(UserWarning, match="exceeds the basis bracket") as rec:
        model.predict(
            np.array([1e-12, 0.5]),
            np.zeros((2, 2)) if has_x else None,
            what="quantile",
            X_scale_new=np.zeros((2, 1)) if has_s else None,
        )
    assert rec[0].filename == __file__


def test_exponential_warnings_point_at_the_caller() -> None:
    model, _, _ = _fit("exponential")
    with pytest.warns(UserWarning) as rec:
        model.predict(
            np.full(2, 0.5),
            np.zeros((2, 2)),
            what="quantile",
            offset_new=np.full(2, -1e3),
        )
    support = [w for w in rec if "h(a|x) < 0" in str(w.message)]
    assert len(support) == 1
    assert all(w.filename == __file__ for w in rec)
