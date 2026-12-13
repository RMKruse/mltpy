"""trust-constr solver fallback for walled exponential auglag fits (ADR 0016, #248)."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis, OrdinalBasis
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

# Designs of #211's grid on which auglag alone stalls at its start (#248):
# (order, shift columns, scale columns, n, offset, seed).
WITNESSES = {
    "linear": (20, 1, 0, 100, "neg", 2),
    "scaled": (20, 1, 1, 100, "zero", 0),
}


def walled_design(order, qd, qs, n, offset, seed, rows="interval"):
    """#211's exponential design: rows [0.9·y, 1.1·y], or exact / left rows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, qd))
    Xs = rng.normal(size=(n, qs)) if qs else None
    eta = -0.3 * X[:, 0] + (0.3 * Xs[:, 0] if Xs is not None else 0.0)
    y = rng.exponential(scale=np.exp(eta))
    off = None if offset == "zero" else np.full(n, -0.5)
    if rows == "interval":
        data = CensoredData.interval_censored(0.9 * y, 1.1 * y)
        censoring = CensoringType.INTERVAL
        top = float((1.1 * y).max())
    elif rows == "left":
        data = CensoredData.left_censored(y, y < np.quantile(y, 0.3))
        censoring = CensoringType.LEFT
        top = float(y.max())
    else:
        data, censoring, top = y, CensoringType.NONE, float(y.max())
    return dict(
        basis=BernsteinBasis(order=order, support=(0.0, 1.01 * top)),
        y=data,
        X=X,
        scaling=Xs,
        offset=off,
        censoring=censoring,
        base_distribution="exponential",
    )


@pytest.fixture(params=sorted(WITNESSES))
def witness(request):
    return walled_design(*WITNESSES[request.param])


def fit(design, **config):
    return optimize(**design, config=OptimizerConfig(random_state=0, **config))


# ---------------------------------------------------------------------------
# The fallback on the #248 witnesses
# ---------------------------------------------------------------------------


def test_auglag_alone_stalls_at_its_start(witness):
    r = fit(witness, solver_fallback=False)
    assert not r.converged
    assert r.solver == "auglag"
    assert r.fallback_search is None
    assert "Inner solver stalled" in r.solver_message


def test_fallback_returns_the_direct_trust_constr_fit(witness):
    alone = fit(witness, solver_fallback=False)
    r = fit(witness)
    direct = fit(witness, solver="trust-constr")
    assert r.converged
    assert r.solver == "trust-constr"
    assert_array_equal(r.theta, direct.theta)
    assert r.log_likelihood == direct.log_likelihood
    assert r.n_restarts == direct.n_restarts
    assert r.verification is not None and direct.verification is not None
    assert r.verification["verdict"] == direct.verification["verdict"] == "verified"
    # The fallback beats auglag's point, by a lot on these designs.
    assert r.log_likelihood > alone.log_likelihood + 1e-3 * witness["y"].n
    # search keeps auglag's records, fallback_search trust-constr's.
    assert r.search is not None and r.fallback_search is not None
    assert r.search.statuses == alone.search.statuses
    assert r.search.objectives == alone.search.objectives
    assert r.fallback_search.statuses == direct.search.statuses
    assert r.fallback_search.objectives == direct.search.objectives
    assert r.solver_message.startswith("auglag found no verified candidate")
    assert direct.solver_message in r.solver_message


def test_fallback_reuses_the_fit_problem(witness, monkeypatch):
    """#297: the fallback is a fresh trust-constr run on the same problem."""
    built, runs = [], []
    real_build = opt._ShiftProblem.build
    real_scipy = opt._optimize_scipy

    def counting_build(*args, **kwargs):
        built.append(real_build(*args, **kwargs))
        return built[-1]

    def scipy_spy(problem, run):
        runs.append((problem, run))
        return real_scipy(problem, run)

    monkeypatch.setattr(opt._ShiftProblem, "build", counting_build)
    monkeypatch.setattr(opt, "_optimize_scipy", scipy_spy)
    r = fit(witness)
    assert r.solver == "trust-constr"
    assert len(built) == 1
    ((problem, run),) = runs
    assert problem is built[0]
    assert run.config.solver == "trust-constr"
    assert run.config.solver_fallback is False


def test_fallback_result_carries_the_fit_pins():
    """#299: the fallback's result carries the fit's fixed coefficients.

    With β pinned at 0 the scaled witness still stalls under auglag and
    falls back to trust-constr.
    """
    design = walled_design(*WITNESSES["scaled"])
    beta = design["basis"].order + 1
    alone = fit(design, fixed_params={beta: 0.0}, solver_fallback=False)
    r = fit(design, fixed_params={beta: 0.0})
    assert not alone.converged
    assert r.converged
    assert r.solver == "trust-constr"
    assert r.fallback_search is not None
    assert dict(alone.fixed_coefficients) == {beta: 0.0}
    assert dict(r.fixed_coefficients) == {beta: 0.0}


def test_fallback_is_off_for_an_explicit_other_solver(witness):
    for solver in ("slsqp", "trust-constr"):
        r = fit(witness, solver=solver)
        assert r.solver == solver
        assert r.fallback_search is None


# ---------------------------------------------------------------------------
# Fits that never fall back
# ---------------------------------------------------------------------------


def test_verified_walled_auglag_fit_is_unchanged():
    design = walled_design(3, 1, 0, 100, "neg", 2)
    r = fit(design)
    alone = fit(design, solver_fallback=False)
    assert r.converged
    assert r.solver == "auglag"
    assert r.fallback_search is None
    assert_array_equal(r.theta, alone.theta)
    assert r.solver_message == alone.solver_message


# One outer iteration and no polish leave auglag without a verified point:
# unverified, or with no usable candidate at all.
_CRIPPLED = dict(
    auglag_options=replace(
        opt._fit_auglag_options(OptimizerConfig()), max_outer_iter=1
    ),
    polish=False,
)


def outcome(design, **config):
    """A comparable summary: the raised error, or θ, message and solver."""
    try:
        r = fit(design, **config)
    except RuntimeError as exc:
        return ("raised", type(exc).__name__, str(exc))
    return (
        "returned",
        r.theta.tobytes(),
        r.solver_message,
        r.solver,
        r.fallback_search is None,
        r.converged,
    )


@pytest.mark.parametrize("rows", ["exact", "interval", "left"])
def test_only_walled_rows_trigger_the_fallback(rows):
    design = walled_design(6, 1, 0, 100, "neg", 0, rows=rows)
    alone = outcome(design, solver_fallback=False, **_CRIPPLED)
    assert alone[0] == "raised" or not alone[-1]
    if rows == "exact":
        assert outcome(design, **_CRIPPLED) == alone
    else:
        r = fit(design, **_CRIPPLED)
        assert r.fallback_search is not None
        assert r.solver == "trust-constr"
        assert r.converged


def test_non_exponential_interval_fit_does_not_fall_back():
    design = walled_design(6, 1, 0, 100, "zero", 0)
    design["base_distribution"] = "normal"
    alone = outcome(design, solver_fallback=False, **_CRIPPLED)
    assert alone[0] == "raised" or not alone[-1]
    assert outcome(design, **_CRIPPLED) == alone


# ---------------------------------------------------------------------------
# The trigger predicate
# ---------------------------------------------------------------------------


def _interval(n=6):
    return CensoredData.interval_censored(np.full(n, 1.0), np.full(n, 2.0))


@pytest.mark.parametrize(
    ("y", "weights", "dist", "expected"),
    [
        (np.linspace(0.5, 2.0, 6), None, "exponential", False),
        (
            CensoredData.right_censored(np.linspace(0.5, 2.0, 6), np.ones(6, bool)),
            None,
            "exponential",
            False,
        ),
        (_interval(), None, "exponential", True),
        (
            CensoredData.left_censored(np.linspace(0.5, 2.0, 6), np.ones(6, bool)),
            None,
            "exponential",
            True,
        ),
        (_interval(), None, "normal", False),
        (_interval(), np.zeros(6), "exponential", False),
        (_interval(), np.r_[np.zeros(5), 1e-12], "exponential", True),
    ],
    ids=[
        "exact",
        "right",
        "interval",
        "left",
        "normal",
        "zero_weight",
        "one_positive_weight",
    ],
)
def test_walled_fit_predicate(y, weights, dist, expected):
    basis = BernsteinBasis(order=3, support=(0.0, 3.0))
    assert opt._walled_fit(basis, y, weights, dist) is expected


def test_ordinal_fits_are_not_walled():
    basis = OrdinalBasis(K=4)
    assert opt._walled_fit(basis, _interval(), None, "exponential") is False


# ---------------------------------------------------------------------------
# No usable candidate, and ties
# ---------------------------------------------------------------------------


def _raise_no_usable(*args, **kwargs):
    raise opt._NoUsableCandidate("optimizer.py: no finite, feasible candidate (test)")


def test_auglag_without_usable_candidate_falls_back(monkeypatch, witness):
    direct = fit(witness, solver="trust-constr")
    monkeypatch.setattr(opt, "_optimize_auglag", _raise_no_usable)
    r = fit(witness)
    assert r.solver == "trust-constr"
    assert r.converged
    assert_array_equal(r.theta, direct.theta)
    assert r.search is not None and r.search.starts_attempted == 0
    assert "no usable candidate" in r.solver_message


def test_both_solvers_without_usable_candidate_raise_naming_both(monkeypatch, witness):
    monkeypatch.setattr(opt, "_optimize_auglag", _raise_no_usable)
    monkeypatch.setattr(opt, "_optimize_scipy", _raise_no_usable)
    with pytest.raises(RuntimeError, match="auglag.*trust-constr") as info:
        fit(witness)
    assert isinstance(info.value.__cause__, opt._NoUsableCandidate)


def test_without_fallback_the_original_error_propagates(monkeypatch, witness):
    monkeypatch.setattr(opt, "_optimize_auglag", _raise_no_usable)
    with pytest.raises(opt._NoUsableCandidate, match=r"\(test\)"):
        fit(witness, solver_fallback=False)


def test_tie_keeps_auglag_point(monkeypatch, witness):
    alone = fit(witness, solver_fallback=False)

    def same_point(problem, run):
        run.search.records.append((0.0, alone.theta.copy(), "unverified", 0.0))
        return replace(alone, solver_message="tied (test)")

    monkeypatch.setattr(opt, "_optimize_scipy", same_point)
    r = fit(witness)
    assert r.solver == "auglag"
    assert_array_equal(r.theta, alone.theta)
    assert r.fallback_search is not None
    assert r.search is not None
    assert r.search.statuses == alone.search.statuses
    assert "tied (test)" in r.solver_message
    assert alone.solver_message in r.solver_message


# ---------------------------------------------------------------------------
# OptimizationResult.solver and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
def test_solver_field_names_the_configured_solver(solver):
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    r = optimize(
        BernsteinBasis(order=4, support=(-4.0, 4.0)),
        y,
        config=OptimizerConfig(solver=solver, random_state=0),
    )
    assert r.solver == solver
    assert r.fallback_search is None


def test_solver_field_on_interaction_fit():
    rng = np.random.default_rng(1)
    y = rng.uniform(0.05, 0.95, 40)
    group = (np.arange(40) % 2).astype(float)[:, None]
    basis = InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2))
    r = optimize(basis, y, X=group, config=OptimizerConfig(random_state=0))
    assert r.solver == "auglag"


def test_solver_field_is_none_when_every_coefficient_is_fixed():
    y = np.linspace(-1.0, 1.0, 20)
    r = optimize(
        BernsteinBasis(order=2, support=(-2.0, 2.0)),
        y,
        config=OptimizerConfig(fixed_params={0: -1.0, 1: 0.0, 2: 1.0}),
    )
    assert r.solver is None
    assert r.fallback_search is None


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_solver_fallback_must_be_bool(value):
    with pytest.raises(TypeError, match="solver_fallback"):
        optimize(
            BernsteinBasis(order=2, support=(-2.0, 2.0)),
            np.linspace(-1.0, 1.0, 20),
            config=OptimizerConfig(solver_fallback=value),
        )
