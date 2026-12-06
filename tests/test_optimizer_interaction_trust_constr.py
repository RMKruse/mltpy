"""Interaction trust-constr on the closed-form Hessian (ADR 0012, Decision 5).

Interaction trust-constr fits without exponential support rows run on the
closed-form observed information ``_hessian_interaction`` with the fixed
initial barrier 1e-6, as shift-path fits do; Laplace keeps BFGS. The routing
itself is pinned in ``test_optimizer_sparse_support.py``. Here every smooth
base, unscaled and scaled, unweighted and weighted (zero weights included),
verifies on trust-constr at auglag's log-likelihood.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis

SMOOTH_BASES = [
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "cauchy",
]


def _design(
    scaled: bool, weighted: bool
) -> tuple[
    InteractionBasis,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    """A 3×2 Bernstein interaction design, n = 80, seed 255."""
    rng = np.random.default_rng(255)
    n = 80
    x = rng.uniform(0.0, 1.0, n)
    x_s = rng.normal(size=(n, 1))
    y = 1.0 + x + rng.normal(size=n) * np.exp(-0.25 * x_s[:, 0])
    basis = InteractionBasis(
        BernsteinBasis(2, (float(y.min() - 0.1), float(y.max() + 0.1))),
        BernsteinBasis(1, (0.0, 1.0)),
    )
    weights = rng.integers(0, 4, n).astype(np.float64) if weighted else None
    if weights is not None:
        weights[:5] = 0.0
    return basis, y, x[:, None], x_s if scaled else None, weights


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
@pytest.mark.parametrize("link", SMOOTH_BASES)
def test_trust_constr_verifies_at_auglag_likelihood(
    link: str, scaled: bool, weighted: bool
) -> None:
    basis, y, X, scaling, weights = _design(scaled, weighted)
    fits = {
        solver: opt.optimize(
            basis,
            y,
            X=X,
            scaling=scaling,
            weights=weights,
            base_distribution=link,
            config=opt.OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
        )
        for solver in ("trust-constr", "auglag")
    }
    tc = fits["trust-constr"]
    assert tc.verification is not None
    assert tc.verification["verdict"] == "verified"
    assert tc.converged
    assert fits["auglag"].converged
    assert_allclose(
        tc.log_likelihood, fits["auglag"].log_likelihood, rtol=1e-10, atol=0
    )
