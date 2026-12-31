"""Interaction trust-constr on the closed-form Hessian (ADR 0012, Decision 5).

Interaction trust-constr fits without exponential support rows run on the
closed-form observed information ``_hessian_interaction`` with the fixed
initial barrier 1e-6, as shift-path fits do; Laplace keeps BFGS. The routing
itself is pinned in ``test_optimizer_sparse_support.py``. Here every smooth
base, unscaled and scaled, unweighted and weighted (zero weights included),
verifies on trust-constr at auglag's log-likelihood. #255's witness, whose
attempts all stop on ``maxiter``, verifies through the active-set polish
(Decision 6).
"""

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose

import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import negative_log_likelihood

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


def _witness() -> tuple[InteractionBasis, np.ndarray, np.ndarray]:
    """#255's witness: 4×2, n = 1000, max-extreme-value, data seed 20261031."""
    rng = np.random.default_rng(20261031)
    X = rng.uniform(-1, 1, (1000, 1))
    y = np.clip(rng.normal(0.4 * X[:, 0], 1), -3.9, 3.9)
    basis = InteractionBasis(
        BernsteinBasis(4, (-4.0, 4.0)), BernsteinBasis(2, (-1.0, 1.0))
    )
    return basis, y, X


def test_maxiter_attempts_are_polished_to_auglag_likelihood() -> None:
    """ADR 0012, Decision 6: the polish runs where the refinement does not.

    On #255's witness every trust-constr attempt stops on ``maxiter``, which
    the SLSQP refinement never refines; before Decision 6 the fit was
    ``rejected`` after four attempts. The active-set polish converges from
    the first attempt's point, the gate verifies it, the test checker
    accepts it, and its log-likelihood is auglag's.

    trust-constr runs with ``max_iter=300``: at the default 1000 the macOS
    runner's arithmetic ends the first attempt on ``xtol`` at iteration 702,
    so it never reaches ``maxiter``. 300 stops every platform on ``maxiter``.
    """
    basis, y, X = _witness()
    fits = {
        solver: opt.optimize(
            basis,
            y,
            X=X,
            base_distribution="max_extreme_value",
            config=opt.OptimizerConfig(
                solver=solver,  # type: ignore[arg-type]
                random_state=0,
                max_iter=300 if solver == "trust-constr" else 1000,
            ),
        )
        for solver in ("trust-constr", "auglag")
    }
    tc = fits["trust-constr"]
    assert tc.raw_success is False
    assert "active-set polish" in tc.solver_message
    assert tc.verification is not None
    assert tc.verification["verdict"] == "verified"
    assert tc.converged
    assert fits["auglag"].converged
    assert_allclose(
        tc.log_likelihood, fits["auglag"].log_likelihood, rtol=1e-10, atol=0
    )

    a, ad = O.bernstein(y, 4, (-4.0, 4.0))
    bx, _ = O.bernstein(X[:, 0], 2, (-1.0, 1.0))
    design = O.InteractionDesign("max_extreme_value", a, ad, bx)

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        out = negative_log_likelihood(
            t, basis, y, X, gradient=True, base_distribution="max_extreme_value"
        )
        assert isinstance(out, tuple)
        return out

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        return (
            float(np.real(design.F(t))) * design.W,
            O.grad_complex_step(design.F, t) * design.W,
        )

    A = np.kron(np.diff(np.eye(5), axis=0), np.eye(3))
    problem = S.Problem(
        design.W,
        library,
        independent,
        A,
        np.zeros(len(A)),
        np.zeros((0, 15)),
        np.zeros(0),
        np.outer(np.linspace(0, 1, 5), np.ones(3)).ravel(),
        definition=design,
    )
    assert S.accept(problem, tc.theta)["accepted"]
