"""Objective constants cannot buy convergence or change invalid-trial signals."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult

import mltpy._attempt as attempt
import mltpy.optimizer as opt
from mltpy._auglag import _objective_center, auglag_minimize
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import InfeasibleParameterError, _CensoredDesign, _get_dist
from mltpy.variables import CensoringType


def test_nonfinite_values_cannot_set_the_center():
    center = _objective_center()
    assert np.isnan(center(np.nan))
    assert center(np.inf) == np.inf
    assert center(3.0) == 0.0
    assert center(10.0) == 7.0


@pytest.mark.parametrize("constant", [0.0, 1e3, -1e3])
def test_stall_cannot_use_force_on_a_slack_row_to_hide_the_gap(constant, monkeypatch):
    steps = iter([-0.1, 5e-7, 5e-7])
    monkeypatch.setattr(
        "mltpy._auglag.minimize",
        lambda fun, x, **kwargs: OptimizeResult(
            x=np.array([next(steps)]), nit=1, success=True
        ),
    )
    result = auglag_minimize(
        lambda x: (constant + float(x[0]), np.ones(1)),
        np.zeros(1),
        A_ineq=np.ones((1, 1)),
        b_ineq=np.zeros(1),
        C_eq=None,
        d_eq=None,
    )
    assert not result.converged
    assert "duality gap" in result.message


@pytest.mark.parametrize("constant", [0.0, 1e3, -1e3, 1e6, -1e6])
@pytest.mark.parametrize("slope", [0.0, 1e-6, 0.024, 1.0])
def test_smooth_stall_classification(constant, slope, monkeypatch):
    # A failed inner solve leaves this smooth quadratic at the same point.
    monkeypatch.setattr(
        "mltpy._auglag.minimize",
        lambda fun, x, **kwargs: OptimizeResult(x=x.copy(), nit=0, success=True),
    )

    def fun(x):
        return constant + 0.5 * float(x @ x), x.copy()

    result = auglag_minimize(
        fun,
        np.array([slope]),
        A_ineq=None,
        b_ineq=None,
        C_eq=None,
        d_eq=None,
    )
    assert result.converged == (slope <= 1e-6)
    assert_allclose(result.fun, fun(result.theta)[0])


@pytest.mark.parametrize("constant", [0.0, 1e3, -1e3, 1e6, -1e6])
def test_smooth_constrained_solution_under_translation(constant):
    def fun(x):
        d = x - np.array([0.0, 2.0])
        return constant + 0.5 * float(d @ d), d

    result = auglag_minimize(
        fun,
        np.zeros(2),
        A_ineq=np.array([[1.0, 0.0]]),
        b_ineq=np.ones(1),
        C_eq=None,
        d_eq=None,
    )
    assert result.converged
    assert_allclose(result.theta, [1.0, 2.0], atol=1e-6)
    assert_allclose(result.fun - constant, 0.5, atol=1e-7)


@pytest.mark.parametrize("use_gradient", [True, False])
@pytest.mark.parametrize("constant", [0.0, 1e3, -1e3, 1e12, -1e12])
def test_invalid_trials_before_and_after_first_valid_value(
    use_gradient, constant, monkeypatch
):
    def value(theta):
        if theta[0] < 0:
            raise InfeasibleParameterError("outside the analytical domain")
        return constant + float(theta @ theta)

    monkeypatch.setattr(_CensoredDesign, "nll", lambda self, t, dist: value(t))
    monkeypatch.setattr(
        _CensoredDesign, "nll_and_grad", lambda self, t, dist: (value(t), 2 * t)
    )
    design = _CensoredDesign.build(
        BernsteinBasis(1, (0.0, 1.0)),
        np.array([0.5]),
        CensoringType.NONE,
        None,
        None,
        None,
        None,
    )
    objective = opt._make_objective(design, _get_dist("normal"), use_gradient)
    for theta, expected in [
        ([-1.0, 0.0], opt._INFEASIBLE_NLL),
        ([1.0, 2.0], 0.0),
        ([2.0, 3.0], 8.0),
        ([-1.0, 0.0], opt._INFEASIBLE_NLL),
    ]:
        output = objective(np.array(theta))
        assert (output[0] if use_gradient else output) == expected
        if use_gradient:
            assert np.all(np.isfinite(output[1]))


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
@pytest.mark.parametrize(
    "path", ["shift", "scaled", "pinned", "interaction", "scaled_interaction"]
)
def test_fit_callbacks_and_invalid_trials_are_translation_invariant(
    solver, path, monkeypatch
):
    rng = np.random.default_rng(202)
    y = rng.uniform(0.15, 0.85, 40)
    X = rng.uniform(0.0, 1.0, (40, 1))
    xs = rng.uniform(-1.0, 1.0, (40, 1))
    basis = BernsteinBasis(1, (0.0, 1.0))
    kwargs = dict(X=X)
    if "interaction" in path:
        basis = InteractionBasis(basis, BernsteinBasis(1, (0.0, 1.0)))
        kwargs["X"] = X[:, 0]
    if "scaled" in path:
        kwargs["scaling"] = xs
    config = opt.OptimizerConfig(
        solver=solver,
        random_state=202,
        max_restarts=0,
        polish=False,
        fixed_params={2: 0.2} if path == "pinned" else None,
    )
    # Every fit-time evaluation: the interaction kernel, or the shift
    # design's methods (#300).
    if "interaction" in path:
        raws = {(opt, "_interaction_nll_and_grad"): opt._interaction_nll_and_grad}
    else:
        raws = {
            (_CensoredDesign, "nll"): _CensoredDesign.nll,
            (_CensoredDesign, "nll_and_grad"): _CensoredDesign.nll_and_grad,
        }
    actual_solver = opt.auglag_minimize if solver == "auglag" else attempt.minimize
    seen = []

    def inspect(fun, x, **options):
        bad = np.full_like(x, -1.0)
        bad[0] = 1.0
        value, grad = fun(bad)
        assert value == opt._INFEASIBLE_NLL
        assert np.all(np.isfinite(grad))
        assert fun(x)[0] == 0.0
        seen.append(True)
        return actual_solver(fun, x, **options)

    monkeypatch.setattr(
        "mltpy.optimizer.auglag_minimize"
        if solver == "auglag"
        else "mltpy._attempt.minimize",
        inspect,
    )
    baseline = None
    for constant in [0.0, 1e3, -1e3]:
        for (owner, name), raw in raws.items():

            def shifted(*args, _raw=raw, **kw):
                result = _raw(*args, **kw)
                if isinstance(result, tuple):
                    return result[0] + constant, result[1]
                return result + constant

            monkeypatch.setattr(owner, name, shifted)
        result = opt.optimize(basis, y, config=config, **kwargs)
        if baseline is None:
            baseline = result
        assert result.converged == baseline.converged
        assert_allclose(result.theta, baseline.theta, rtol=2e-5, atol=2e-6)
    assert len(seen) == 3


@pytest.mark.parametrize("constant", [0.0, 1e3, -1e3, 1e12, -1e12])
def test_candidate_ordering_retains_original_objective_units(constant):
    candidates = iter(
        [
            OptimizeResult(x=np.array([3.0]), success=False),
            OptimizeResult(x=np.array([1.0]), success=False),
            OptimizeResult(x=np.array([2.0]), success=False),
        ]
    )
    best, value, _ = opt._restart_loop(
        np.zeros(1),
        opt.OptimizerConfig(max_restarts=2),
        lambda x: x,
        lambda x: next(candidates),
        lambda r: r.success,
        lambda r: float(r.x[0] ** 2) + constant,
        verification_fn=lambda r: {
            "verdict": "rejected",
            "primal_violation": 0.0,
            "reason": "nonstationary",
        },
    )
    assert best.x[0] == 1.0
    assert value - constant == 1.0
