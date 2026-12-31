"""Tracer bullet for scaling terms — issue #70.

The smallest vertical slice exercising the heteroskedastic CTM path:
``CensoringType.NONE`` × normal base × scaling design.

Acceptance criteria (from #70):

* ``MLT(order=..., support=..., scaling=...)`` accepts the kwarg and fits
  without raising on exact + normal data.
* ``_ll_none`` and its gradient handle the ``[theta_b | beta | gamma]`` layout;
  analytical gradient matches ``scipy.optimize.check_grad`` at the fitted point.
* R reference fixture for ``tram::BoxCox(scale=~x_s)`` lands in ``reference/``.
* θ, β, γ, and log-lik match R: ``test_tram_boxcox_scaling`` compares the
  ``BoxCox`` wrapper with the fixture, and the tests here check that ``MLT``
  gives the wrapper's fit on the same solver (#312).

The fixture is produced by ``reference/generate_reference.R`` (block "Scaling-terms
tracer (issue #70)").
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from mltpy import MLT
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import negative_log_likelihood
from mltpy.optimizer import OptimizerConfig
from mltpy.tram import BoxCox
from mltpy.variables import CensoringType

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"
_FIXTURE_FILES = [
    "scaling_boxcox_normal_y.txt",
    "scaling_boxcox_normal_x_d.txt",
    "scaling_boxcox_normal_x_s.txt",
    "scaling_boxcox_normal_support.txt",
    "scaling_boxcox_normal_theta.txt",
]


def _load_scaling_fixture() -> dict:
    paths = [REF_DIR / name for name in _FIXTURE_FILES]
    if not all(p.exists() for p in paths):
        pytest.skip(
            "scaling_boxcox_normal_* reference files not yet generated — "
            "run Rscript reference/generate_reference.R"
        )
    y = np.loadtxt(paths[0])
    x_d = np.loadtxt(paths[1]).reshape(-1, 1)
    x_s = np.loadtxt(paths[2]).reshape(-1, 1)
    support = tuple(np.loadtxt(paths[3]))
    q_d = x_d.shape[1]
    q_s = x_s.shape[1]
    p = len(np.loadtxt(paths[4])) - q_d - q_s
    return {
        "y": y,
        "x_d": x_d,
        "x_s": x_s,
        "support": (float(support[0]), float(support[1])),
        "p": p,
        "q_d": q_d,
        "q_s": q_s,
    }


@pytest.fixture(scope="module")
def scaling_ref() -> dict:
    return _load_scaling_fixture()


@pytest.fixture(scope="module", params=["auglag", "trust-constr"])
def mlt_and_boxcox(
    request: pytest.FixtureRequest, scaling_ref: dict
) -> tuple[MLT, BoxCox]:
    """``MLT`` and ``BoxCox`` fitted on the same data with the same settings."""
    models = tuple(
        cls(
            order=scaling_ref["p"] - 1,
            support=scaling_ref["support"],
            scaling=scaling_ref["x_s"],
            optimizer_config=OptimizerConfig(solver=request.param, random_state=0),
        )
        for cls in (MLT, BoxCox)
    )
    for model in models:
        model.fit(scaling_ref["y"], X=scaling_ref["x_d"])
    return models


def test_mlt_accepts_scaling_kwarg(scaling_ref: dict) -> None:
    """MLT(..., scaling=X_s) must accept the kwarg and fit without raising."""
    model = MLT(
        order=scaling_ref["p"] - 1,
        support=scaling_ref["support"],
        scaling=scaling_ref["x_s"],
    )
    model.fit(scaling_ref["y"], X=scaling_ref["x_d"])
    assert model.is_fitted_
    assert model.theta_ is not None
    assert model.theta_.shape == (
        scaling_ref["p"] + scaling_ref["q_d"] + scaling_ref["q_s"],
    )


def test_scaling_theta_matches_wrapper(
    mlt_and_boxcox: tuple[MLT, BoxCox], scaling_ref: dict
) -> None:
    """``MLT``'s θ is exactly ``BoxCox``'s, which is compared with R.

    Both classes make the same ``optimize()`` call, so the fits are identical.
    """
    p, q_d = scaling_ref["p"], scaling_ref["q_d"]
    mlt, boxcox = mlt_and_boxcox
    np.testing.assert_array_equal(mlt.theta_, boxcox.theta_)
    # tram's BoxCox fits h − x·β, so ``beta_`` (R's sign) is MLT's β negated.
    np.testing.assert_array_equal(mlt.theta_[p : p + q_d], -boxcox.beta_)


def test_scaling_log_likelihood_matches_wrapper(
    mlt_and_boxcox: tuple[MLT, BoxCox], scaling_ref: dict
) -> None:
    """The fit's log-lik and ``score()`` are exactly ``BoxCox``'s."""
    mlt, boxcox = mlt_and_boxcox
    assert mlt.result_.log_likelihood == boxcox.result_.log_likelihood
    y, x_d, x_s = scaling_ref["y"], scaling_ref["x_d"], scaling_ref["x_s"]
    assert mlt.score(y, X=x_d, X_scale=x_s) == boxcox.score(y, X=x_d, X_scale=x_s)


def test_scaling_gamma_exposed(scaling_ref: dict) -> None:
    """``gamma_`` returns the γ block of ``theta_``."""
    model = MLT(
        order=scaling_ref["p"] - 1,
        support=scaling_ref["support"],
        scaling=scaling_ref["x_s"],
    )
    model.fit(scaling_ref["y"], X=scaling_ref["x_d"])
    p, q_d = scaling_ref["p"], scaling_ref["q_d"]
    assert model.gamma_.shape == (scaling_ref["q_s"],)
    np.testing.assert_array_equal(model.gamma_, model.theta_[p + q_d :])


def test_scaling_analytical_gradient_matches_finite_difference(
    scaling_ref: dict,
) -> None:
    """At the fitted θ the analytical gradient of -ℓ matches finite differences.

    Uses :func:`scipy.optimize.check_grad`-style central differences on
    :func:`negative_log_likelihood` with ``gradient=True``.  The γ block is the
    non-linear coupling term (∂h/∂γ = h_0(y) · X_s · exp(x_s · γ)), so
    independently verifying its column of the gradient is the most likely
    failure mode of this slice.
    """
    p = scaling_ref["p"]
    basis = BernsteinBasis(order=p - 1, support=scaling_ref["support"])
    model = MLT(
        order=p - 1,
        support=scaling_ref["support"],
        scaling=scaling_ref["x_s"],
    )
    model.fit(scaling_ref["y"], X=scaling_ref["x_d"])
    theta = model.theta_.copy()

    def f_only(t: np.ndarray) -> float:
        return float(
            negative_log_likelihood(
                t,
                basis,
                scaling_ref["y"],
                X=scaling_ref["x_d"],
                censoring=CensoringType.NONE,
                gradient=False,
                base_distribution="normal",
                scaling=scaling_ref["x_s"],
            )
        )

    _, grad_analytic = negative_log_likelihood(
        theta,
        basis,
        scaling_ref["y"],
        X=scaling_ref["x_d"],
        censoring=CensoringType.NONE,
        gradient=True,
        base_distribution="normal",
        scaling=scaling_ref["x_s"],
    )
    # ``approx_fprime`` is a forward-difference rule whose accuracy floor with
    # ``epsilon=1e-6`` is ~1e-4 — far above the analytic gradient magnitude at
    # the MLE (≈ 0 to optimiser tolerance).  Compare central differences with a
    # smaller epsilon, and relax atol to a margin where forward-diff alone
    # would still give the wrong answer.
    eps = 1e-5
    grad_fd = np.zeros_like(theta)
    for i in range(theta.size):
        tp = theta.copy()
        tp[i] += eps
        tm = theta.copy()
        tm[i] -= eps
        grad_fd[i] = (f_only(tp) - f_only(tm)) / (2.0 * eps)
    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-3, atol=1e-4)
