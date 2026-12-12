"""R reference for shift-path ``Survreg`` residuals and trafo (issue #291).

``reference/generate_reference.R`` fits a right-censored Weibull
``tram::Survreg(Surv(y, event) ~ x1 + x2 + x3, order = 1)`` and writes its
``coef(as.mlt(fit))``: the affine baseline ``c₀ + c₁·log y`` followed by
β_R, with ``h − x·β_R``.  mltpy's ``Survreg(order=1)`` is the same model in
``LogBernsteinBasis`` coordinates: with ``t = (log y − log a)/(log b − log a)``
the baseline is ``θ₀ + (θ₁ − θ₀)·t``, so ``θ₀ = c₀ + c₁·log a``,
``θ₁ = c₀ + c₁·log b`` and ``β = −β_R``.  Mapping R's θ (rather than
comparing two fits) keeps the comparison independent of where either
optimiser stopped.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from mltpy.tram import Survreg
from mltpy.variables import CensoredData

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"

_KEYS = (
    "y",
    "event",
    "x",
    "support",
    "theta",
    "score",
    "coxsnell",
    "deviance",
    "trafo_grid",
    "trafo_expected",
)


def load_ref() -> dict[str, np.ndarray]:
    """Load the ``residuals_survreg_*`` files, skipping when absent."""
    paths = {k: REF_DIR / f"residuals_survreg_{k}.txt" for k in _KEYS}
    if not all(p.exists() for p in paths.values()):
        pytest.skip(
            "residuals_survreg_* reference files not yet generated — "
            "run Rscript reference/generate_reference.R"
        )
    return {k: np.loadtxt(p) for k, p in paths.items()}


def theta_from_r(ref: dict[str, np.ndarray]) -> np.ndarray:
    """Map R's ``coef(as.mlt(fit))`` into mltpy's ``[θ₀, θ₁ | β]``."""
    c0, c1 = ref["theta"][:2]
    log_a, log_b = np.log(ref["support"])
    return np.concatenate(
        [[c0 + c1 * log_a, c0 + c1 * log_b], -ref["theta"][2:]]
    ).astype(np.float64)


def fit_survreg(ref: dict[str, np.ndarray]) -> Survreg:
    """mltpy's own ``Survreg(order=1)`` fit on the reference data."""
    cd = CensoredData.right_censored(ref["y"], censored=ref["event"] == 0)
    a, b = ref["support"]
    return Survreg(support=(float(a), float(b)), order=1).fit(cd, X=ref["x"])


def survreg_at_r_theta(ref: dict[str, np.ndarray]) -> Survreg:
    """A fitted ``Survreg`` with R's θ injected in mltpy's layout."""
    model = fit_survreg(ref)
    model.theta_ = theta_from_r(ref)
    return model
