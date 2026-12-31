"""R parity for ``BoxCox(scaling=X_s)`` — issue #73.

End-to-end coverage of the ``tram::BoxCox(y ~ x_d, data, scale=~x_s)``
convenience surface: the kwarg must thread through to the scaled-baseline
likelihood (#71) and the scaled-predict path (#72) without callers having to
reach for :class:`mltpy.MLT` directly.

Reference data is reused from the #70 fit fixture
(``scaling_boxcox_normal_*``) and the #72 predict fixtures
(``scaling_predict_*``), all produced by ``reference/generate_reference.R``
from a ``tram::BoxCox`` fit.  This module holds their only comparison with R;
``test_scaling_basic`` and ``test_scaling_predict`` check that
:class:`mltpy.MLT` gives the same fit and predictions as ``BoxCox`` (#312).

Sign conventions:

* ``tram::BoxCox`` uses ``negative = TRUE`` (so ``h − X·β``).  mltpy
  parametrises ``h + X·β``; ``beta_`` has R's sign and compares against
  ``β_R`` directly.
* γ is sign-aligned across the two parameterisations
  (ADR 0002, Decision 5).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from mltpy.optimizer import OptimizerConfig
from mltpy.tram import BoxCox

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"

_FIT_FILES = [
    "scaling_boxcox_normal_y.txt",
    "scaling_boxcox_normal_x_d.txt",
    "scaling_boxcox_normal_x_s.txt",
    "scaling_boxcox_normal_support.txt",
    "scaling_boxcox_normal_theta.txt",
    "scaling_boxcox_normal_loglik.txt",
]

_PREDICT_FILES = [
    "scaling_predict_x_d_new.txt",
    "scaling_predict_x_s_new.txt",
    "scaling_predict_q_grid.txt",
    "scaling_predict_prob_grid.txt",
    "scaling_predict_distribution.txt",
    "scaling_predict_density.txt",
    "scaling_predict_hazard.txt",
    "scaling_predict_survivor.txt",
    "scaling_predict_quantile.txt",
]


def _load(name: str) -> np.ndarray:
    return np.loadtxt(REF_DIR / name)


def _maybe_skip(files: list[str]) -> None:
    if not all((REF_DIR / f).exists() for f in files):
        pytest.skip(
            "scaling reference files not yet generated — "
            "run Rscript reference/generate_reference.R"
        )


@pytest.fixture(scope="module")
def boxcox_scaling_ref() -> dict:
    _maybe_skip(_FIT_FILES)
    y = _load("scaling_boxcox_normal_y.txt")
    x_d = _load("scaling_boxcox_normal_x_d.txt").reshape(-1, 1)
    x_s = _load("scaling_boxcox_normal_x_s.txt").reshape(-1, 1)
    support = tuple(_load("scaling_boxcox_normal_support.txt"))
    theta_full = _load("scaling_boxcox_normal_theta.txt")
    ll = float(_load("scaling_boxcox_normal_loglik.txt"))
    q_d = x_d.shape[1]
    q_s = x_s.shape[1]
    p = len(theta_full) - q_d - q_s
    return {
        "y": y,
        "x_d": x_d,
        "x_s": x_s,
        "support": (float(support[0]), float(support[1])),
        "p": p,
        "q_d": q_d,
        "q_s": q_s,
        "theta_b": theta_full[:p],
        "beta_r": theta_full[p : p + q_d],
        "gamma_r": theta_full[p + q_d :],
        "log_likelihood": ll,
    }


@pytest.fixture(scope="module")
def fitted_boxcox(boxcox_scaling_ref: dict) -> BoxCox:
    p = boxcox_scaling_ref["p"]
    model = BoxCox(
        support=boxcox_scaling_ref["support"],
        order=p - 1,
        scaling=boxcox_scaling_ref["x_s"],
    )
    model.fit(boxcox_scaling_ref["y"], X=boxcox_scaling_ref["x_d"])
    return model


@pytest.fixture(scope="module", params=["auglag", "trust-constr"])
def fitted_boxcox_per_solver(
    request: pytest.FixtureRequest, boxcox_scaling_ref: dict
) -> BoxCox:
    """The fit compared with R, once per solver."""
    model = BoxCox(
        support=boxcox_scaling_ref["support"],
        order=boxcox_scaling_ref["p"] - 1,
        scaling=boxcox_scaling_ref["x_s"],
        optimizer_config=OptimizerConfig(solver=request.param, random_state=0),
    )
    model.fit(boxcox_scaling_ref["y"], X=boxcox_scaling_ref["x_d"])
    return model


def test_boxcox_accepts_scaling_kwarg(boxcox_scaling_ref: dict) -> None:
    """BoxCox(support=..., scaling=X_s).fit(y, X=X_d) runs without raising."""
    p = boxcox_scaling_ref["p"]
    model = BoxCox(
        support=boxcox_scaling_ref["support"],
        order=p - 1,
        scaling=boxcox_scaling_ref["x_s"],
    )
    model.fit(boxcox_scaling_ref["y"], X=boxcox_scaling_ref["x_d"])
    assert model.is_fitted_
    assert model.theta_ is not None
    assert model.theta_.shape == (
        boxcox_scaling_ref["p"] + boxcox_scaling_ref["q_d"] + boxcox_scaling_ref["q_s"],
    )


def test_boxcox_theta_beta_gamma_match_R(
    fitted_boxcox_per_solver: BoxCox, boxcox_scaling_ref: dict
) -> None:
    """Fitted θ_b, ``beta_`` (R's sign), γ match R at rtol=1e-5/atol=1e-7."""
    model = fitted_boxcox_per_solver
    p = boxcox_scaling_ref["p"]
    q_d = boxcox_scaling_ref["q_d"]
    assert model.theta_ is not None
    theta_b = model.theta_[:p]
    gamma = model.theta_[p + q_d :]

    np.testing.assert_allclose(
        theta_b, boxcox_scaling_ref["theta_b"], rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        model.beta_, boxcox_scaling_ref["beta_r"], rtol=1e-5, atol=1e-7
    )
    # γ is sign-aligned across the two parameterisations (ADR 0002, Decision 5).
    np.testing.assert_allclose(
        gamma, boxcox_scaling_ref["gamma_r"], rtol=1e-5, atol=1e-7
    )


def test_boxcox_log_likelihood_matches_R(
    fitted_boxcox_per_solver: BoxCox, boxcox_scaling_ref: dict
) -> None:
    """The fit's log-lik and ``score()`` on its data match R at rtol=1e-6."""
    ref = boxcox_scaling_ref
    model = fitted_boxcox_per_solver
    assert model.result_ is not None
    np.testing.assert_allclose(
        model.result_.log_likelihood,
        ref["log_likelihood"],
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        model.score(ref["y"], X=ref["x_d"], X_scale=ref["x_s"]),
        ref["log_likelihood"],
        rtol=1e-6,
        atol=1e-8,
    )


def test_boxcox_gamma_property(fitted_boxcox: BoxCox, boxcox_scaling_ref: dict) -> None:
    """``gamma_`` returns the γ block (sign-aligned with R)."""
    np.testing.assert_allclose(
        fitted_boxcox.gamma_, boxcox_scaling_ref["gamma_r"], rtol=1e-5, atol=1e-7
    )


def test_boxcox_feature_names_scaling_default(fitted_boxcox: BoxCox) -> None:
    """``feature_names_scaling_`` falls back to ``X1, X2, ...`` for ndarray input."""
    assert fitted_boxcox.feature_names_scaling_ == ["X1"]


def test_boxcox_feature_names_scaling_from_dataframe(
    boxcox_scaling_ref: dict,
) -> None:
    """A pandas DataFrame's column names propagate to ``feature_names_scaling_``."""
    pd = pytest.importorskip("pandas")
    p = boxcox_scaling_ref["p"]
    x_s_df = pd.DataFrame(boxcox_scaling_ref["x_s"], columns=["het_x"])
    model = BoxCox(
        support=boxcox_scaling_ref["support"],
        order=p - 1,
        scaling=x_s_df,
    )
    model.fit(boxcox_scaling_ref["y"], X=boxcox_scaling_ref["x_d"])
    assert model.feature_names_scaling_ == ["het_x"]


def test_boxcox_gamma_raises_without_scaling(boxcox_scaling_ref: dict) -> None:
    """Accessing ``gamma_`` on a non-scaling fit raises ValueError."""
    p = boxcox_scaling_ref["p"]
    model = BoxCox(support=boxcox_scaling_ref["support"], order=p - 1)
    model.fit(boxcox_scaling_ref["y"], X=boxcox_scaling_ref["x_d"])
    with pytest.raises(ValueError, match="scaling="):
        _ = model.gamma_
    with pytest.raises(ValueError, match="scaling="):
        _ = model.feature_names_scaling_


def _predict_on_grid(model: BoxCox, grid: np.ndarray, what: str) -> np.ndarray:
    """``predict`` at each grid point (slowest) × R newdata row, as R's files."""
    x_d_new = _load("scaling_predict_x_d_new.txt").reshape(-1, 1)
    x_s_new = _load("scaling_predict_x_s_new.txt").reshape(-1, 1)
    k, m = grid.size, x_d_new.shape[0]
    return model.predict(
        np.repeat(grid, m),
        X_new=np.tile(x_d_new, (k, 1)),
        X_scale_new=np.tile(x_s_new, (k, 1)),
        what=what,
    )


@pytest.mark.parametrize("what", ["distribution", "survivor", "density", "hazard"])
def test_boxcox_predict_matches_R(fitted_boxcox: BoxCox, what: str) -> None:
    """``predict(y_new, X_new, X_scale_new, what=...)`` matches R on a grid."""
    _maybe_skip(_PREDICT_FILES)
    got = _predict_on_grid(fitted_boxcox, _load("scaling_predict_q_grid.txt"), what)
    expected = _load(f"scaling_predict_{what}.txt")
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)


def test_boxcox_predict_quantile_matches_R(fitted_boxcox: BoxCox) -> None:
    """``predict(..., what='quantile')`` matches R on a probability grid.

    The band is the ``rtol=1e-3`` of the interaction-basis quantile parity test
    (#67).  It covers the error of R's grid-and-spline ``qmlt`` inversion:
    mltpy's bisection differs from R by up to 2.7e-4 at R's own θ too, while
    the difference between the two fits' θ moves the quantiles by 1e-6.
    """
    _maybe_skip(_PREDICT_FILES)
    prob_grid = _load("scaling_predict_prob_grid.txt")
    got = _predict_on_grid(fitted_boxcox, prob_grid, "quantile")
    expected = _load("scaling_predict_quantile.txt")
    np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3)


def test_boxcox_predict_requires_X_scale_new(
    fitted_boxcox: BoxCox,
    boxcox_scaling_ref: dict,
) -> None:
    """When fitted with ``scaling=``, ``predict`` errors out without X_scale_new."""
    x_d_new = boxcox_scaling_ref["x_d"][:3]
    y_new = boxcox_scaling_ref["y"][:3]
    with pytest.raises(ValueError, match="X_scale_new must be"):
        fitted_boxcox.predict(y_new, X_new=x_d_new, what="distribution")
