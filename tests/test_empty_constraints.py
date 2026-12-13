"""Binary ordinal fits have one cutpoint and no monotonicity inequalities."""

from types import SimpleNamespace
from typing import Any, Literal, cast

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult, minimize

import mltpy.optimizer as optimizer
from mltpy import (
    ConditionalTransformationModel,
    OptimizerConfig,
    OrderedVariable,
    OrdinalBasis,
    Polr,
)
from mltpy._polish import PolishProblem
from mltpy._rows import FitRows
from mltpy.basis import BernsteinBasis
from mltpy.constraints import build_constraint_matrices, build_constraints
from mltpy.likelihood import negative_log_likelihood
from mltpy.variables import CensoringType


@pytest.mark.parametrize("api", ["polr", "ordinal"])
@pytest.mark.parametrize("design", ["intercept", "regression", "pinned"])
def test_binary_fits_pass_independent_gate(
    api: str, design: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    level = np.array([1] * 20 + [2] * 30 + [1] * 30 + [2] * 20)
    X = None if design == "intercept" else np.repeat([-1.0, 1.0], 50)[:, None]
    expected = np.array([0.0] if X is None else [0.0, np.log(1.5)])
    _, cd = OrderedVariable.from_labels(level, (1, 2))
    basis = cast(BernsteinBasis, OrdinalBasis(K=2))
    oracle = O.OrdinalDesign("logistic", 2, level, X)

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        return oracle.W * float(oracle.F(t).real), oracle.W * O.grad_complex_step(
            oracle.F, t
        )

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        result = negative_log_likelihood(
            t,
            basis,
            cd,
            X=X,
            censoring=CensoringType.INTERVAL,
            base_distribution="logistic",
            gradient=True,
        )
        assert isinstance(result, tuple)
        return result

    pin = design == "pinned"
    problem = S.Problem(
        W=oracle.W,
        f_lib=library,
        f_ind=independent,
        A=np.zeros((0, expected.size)),
        b=np.zeros(0),
        C=np.array([[0.0, 1.0]]) if pin else np.zeros((0, expected.size)),
        d=expected[1:] if pin else np.zeros(0),
        anchor=expected,
        definition=oracle,
    )
    # Inspect the actual SciPy boundary, including the fixed-parameter reduction.
    calls: list[str] = []

    # SciPy accepts heterogeneous constraint and solver keyword arguments.
    def inspect_constraints(
        fun: S.Objective, x0: S.Arr, **kwargs: Any
    ) -> OptimizeResult:
        for constraint in kwargs["constraints"]:
            values = (
                constraint["fun"](x0)
                if isinstance(constraint, dict)
                else constraint.A @ x0
            )
            assert np.size(values) > 0
        calls.append(kwargs["method"])
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr("mltpy._attempt.minimize", inspect_constraints)
    for solver in ("auglag", "slsqp", "trust-constr"):
        config = OptimizerConfig(
            solver=solver,
            tol=1e-10,
            max_restarts=0,
            random_state=198,
            fixed_params={1: expected[1]} if pin else None,
        )
        model: ConditionalTransformationModel
        if api == "polr":
            model = Polr(levels=(1, 2), optimizer_config=config).fit(level, X)
        else:
            model = ConditionalTransformationModel(
                basis,
                censoring=CensoringType.INTERVAL,
                base_distribution="logistic",
                optimizer_config=config,
            ).fit(cd, X)
        assert model.result_ is not None and model.result_.converged
        assert model.theta_ is not None
        out = S.accept(problem, model.theta_)
        assert out["strict"]["verdict"] == "accepted", out["strict"]
        # Full-rank strict acceptance implies the MFCQ certificate (ADR 0011).
        assert out["mfcq"]["verdict"] == "certified", out["mfcq"]
        assert_allclose(model.theta_, expected, rtol=0, atol=1e-6)
    assert calls == ["slsqp", "slsqp", "trust-constr", "slsqp"]


@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
@pytest.mark.parametrize("extra", ["none", "boundary", "support", "scaled_support"])
def test_one_cutpoint_keeps_only_nonempty_constraints(
    solver: Literal["slsqp", "trust-constr"], extra: str
) -> None:
    constraints = build_constraints(
        1,
        solver=solver,
        total_params=2,
        lower=0.5 if extra == "boundary" else None,
        nonneg_lower=extra in ("support", "scaled_support"),
        X=np.array([[-1.0], [1.0]]) if extra == "support" else None,
        q_s=1 if extra == "scaled_support" else 0,
        X_scale=np.array([[-1.0], [1.0]]) if extra == "scaled_support" else None,
        offset=np.array([0.1, -0.1]) if extra == "scaled_support" else None,
    )
    assert len(constraints) == (0 if extra == "none" else 1)
    theta = np.array([0.5, 0.0])
    expected = {"boundary": [0.0], "support": [0.5, 0.5], "scaled_support": [0.6, 0.4]}
    for constraint in constraints:
        if isinstance(constraint, dict):
            values = constraint["fun"](theta)
        elif hasattr(constraint, "A"):
            values = constraint.A @ theta - constraint.lb
        else:
            values = constraint.fun(theta)
        assert_allclose(np.atleast_1d(values), expected[extra])


@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
def test_interaction_scipy_omits_empty_rows(
    solver: Literal["slsqp", "trust-constr"], monkeypatch: pytest.MonkeyPatch
) -> None:
    def quadratic(theta: S.Arr) -> tuple[float, S.Arr]:
        return float(theta @ theta), 2 * theta

    # SciPy accepts heterogeneous constraint and solver keyword arguments.
    def inspect_constraints(
        fun: S.Objective, x0: S.Arr, **kwargs: Any
    ) -> OptimizeResult:
        assert kwargs["constraints"] == []
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr("mltpy._attempt.minimize", inspect_constraints)
    cm = build_constraint_matrices(1)
    config = OptimizerConfig(solver=solver, max_restarts=0)
    # The path reads these members of an _InteractionProblem (#297).
    problem = SimpleNamespace(
        rows=FitRows(n_params=1, total_params=1, matrices=cm),
        true_nll=lambda t: quadratic(t)[0],
        hessian=lambda t: 2 * np.eye(1),
        verify=lambda t: optimizer._verify_point(
            t, quadratic, build_constraint_matrices(1), np.ones(1), 1.0
        ),
        weight_sum=1.0,
        nonneg_lower=False,
        exact_hessian=False,
    )
    polish = PolishProblem(
        fun=quadratic,
        hess=lambda t: 2 * np.eye(1),
        A=cm.A_ineq,
        b=cm.b_ineq,
        C=cm.C_eq,
        d=cm.d_eq,
    )
    run = optimizer._Run(
        config=config,
        rng=np.random.default_rng(0),
        search=optimizer._Search(),
        objective=quadratic,
        perturb=lambda t: t,
        start=np.ones(1),
        polish=polish if solver == "trust-constr" else None,
        kink_polish=None,
    )
    result = optimizer._interaction_scipy(
        cast(optimizer._InteractionProblem, problem), run
    )
    assert result.converged
    assert_allclose(result.theta, [0.0], rtol=0, atol=1e-8)
