"""Search budget K: exploration starts, ordering, diagnostics and replay (#208)."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.linalg import LinAlgError
from numpy.testing import assert_array_equal

import mltpy.optimizer as opt
from mltpy import MLT, SearchDiagnostics
from mltpy._convergence import primal_violation
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.constraints import build_constraint_matrices
from mltpy.optimizer import OptimizerConfig, optimize

SOLVERS = ["auglag", "slsqp", "trust-constr"]

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def data():
    rng = np.random.default_rng(208)
    n = 40
    y = rng.uniform(0.05, 0.95, n)
    X = rng.normal(size=(n, 2))
    t = rng.exponential(1.0, n)
    return SimpleNamespace(
        y=y,
        X=X,
        t=t,
        offset=rng.normal(0.0, 0.5, n),
        group=(np.arange(n) % 2).astype(float)[:, None],
    )


def design(name, d):
    """Keyword arguments for ``optimize`` and the pins they impose."""
    b = BernsteinBasis(order=4, support=(0.0, 1.0))
    be = BernsteinBasis(order=3, support=(0.0, float(d.t.max()) + 0.1))
    return {
        "plain": (dict(basis=b, y=d.y), {}),
        "covariates_pins": (
            dict(basis=b, y=d.y, X=d.X),
            dict(fixed_params={2: 0.1, 6: -0.2}),
        ),
        "bounds": (dict(basis=b, y=d.y), dict(lower=-2.0, upper=2.5)),
        "exponential_offset": (
            dict(
                basis=be,
                y=d.t,
                X=d.X[:, :1],
                base_distribution="exponential",
                offset=d.offset,
            ),
            {},
        ),
        "scaled_exponential": (
            dict(
                basis=be,
                y=d.t,
                X=d.X[:, :1],
                scaling=d.X[:, 1:],
                base_distribution="exponential",
                offset=d.offset,
            ),
            {},
        ),
        "interaction": (
            dict(
                basis=InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2)),
                y=d.y,
                X=d.group,
            ),
            {},
        ),
        "interaction_exponential": (
            dict(
                basis=InteractionBasis(
                    BernsteinBasis(3, (0.0, float(d.t.max()) + 0.1)), OneHotBasis(K=2)
                ),
                y=d.t,
                X=d.group,
                base_distribution="exponential",
                offset=d.offset,
            ),
            {},
        ),
    }[name]


def fit(kwargs, **config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optimize(config=OptimizerConfig(**config), **kwargs)


def evidence(verdict, primal=0.0):
    return {"verdict": verdict, "primal_violation": primal, "reason": verdict}


def candidate(nll, verdict="verified", primal=0.0, name=None):
    return SimpleNamespace(nll=nll, verification=evidence(verdict, primal), name=name)


def loop(outcomes, perturbed, *, max_restarts=0, weight_sum=1.0, retries=None):
    """Run ``_restart_loop`` on scripted outcomes; return result, search, calls."""
    script = iter(outcomes)
    calls = []

    def run(theta):
        calls.append(theta.copy())
        out = next(script)
        if isinstance(out, Exception):
            raise out
        return out

    perturb_calls = []

    def perturb(theta):
        perturb_calls.append(theta.copy())
        return theta + 100.0

    search = opt._Search(perturbed=perturbed, weight_sum=weight_sum)
    best = opt._restart_loop(
        np.zeros(2),
        OptimizerConfig(max_restarts=max_restarts),
        perturb,
        run,
        lambda r: True,
        lambda r: r.nll,
        verification_fn=lambda r: r.verification,
        search=search,
    )
    return best, search.diagnostics(), calls, perturb_calls


def starts(k):
    return [(opt._search_radius(i), np.full(2, float(i))) for i in range(1, k)]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_default_budget_is_one():
    assert OptimizerConfig().search_budget == 1


@pytest.mark.parametrize("budget", [2.0, True, "5", None])
def test_non_integer_budget_raises_type_error(budget, data):
    kwargs, _ = design("plain", data)
    with pytest.raises(TypeError, match="search_budget must be an integer"):
        fit(kwargs, search_budget=budget)


@pytest.mark.parametrize("budget", [0, -3])
def test_budget_below_one_raises_value_error(budget, data):
    kwargs, _ = design("plain", data)
    with pytest.raises(ValueError, match="search_budget must be at least 1"):
        fit(kwargs, search_budget=budget)


def test_numpy_integer_budget_is_accepted(data):
    kwargs, _ = design("plain", data)
    result = fit(kwargs, search_budget=np.int64(3), random_state=0)
    assert result.search is not None and result.search.budget == 3


def test_radii_follow_audit_protocol_and_repeat():
    assert [opt._search_radius(k) for k in range(1, 9)] == [
        0.1,
        0.1,
        1.0,
        1.0,
        0.1,
        0.1,
        1.0,
        1.0,
    ]


# ---------------------------------------------------------------------------
# Ordering across K starts (synthetic candidates)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("default", "status"),
    [
        (LinAlgError("singular"), "failed"),
        (candidate(np.inf), "unusable"),
        (candidate(-50.0, primal=2e-8), "unusable"),
        (candidate(-50.0, verdict="inconclusive"), "unverified"),
    ],
    ids=["raises", "nonfinite", "infeasible", "unverified"],
)
def test_failed_default_start_loses_to_verified_perturbed_start(default, status):
    good = candidate(4.0, name="good")
    (best, nll, retries), diag, calls, perturbed = loop(
        [default, candidate(9.0, verdict="rejected"), good, candidate(5.0)],
        starts(4),
        max_restarts=3,
    )
    assert best is good and nll == 4.0
    assert retries == 0 and perturbed == []  # no failure retry ran
    assert len(calls) == 4  # every exploration start ran
    assert diag.statuses == (status, "unverified", "verified", "verified")
    assert diag.verified_candidates == 2


def test_no_early_stopping_and_lowest_verified_wins():
    a, b, c = candidate(5.0, name="a"), candidate(3.0, name="b"), candidate(3.0)
    (best, nll, retries), diag, calls, _ = loop([a, b, c], starts(3))
    assert len(calls) == 3
    assert best is b and nll == 3.0 and retries == 0  # tie keeps the earlier start
    assert diag.verified_candidates == 3
    assert diag.runner_up_gap == 0.0


def test_verified_beats_lower_unverified_across_starts():
    cheap = candidate(-1e6, verdict="inconclusive")
    good = candidate(7.0, name="good")
    (best, *_), diag, _, _ = loop([cheap, good], starts(2))
    assert best is good
    assert diag.objectives == (-1e6, 7.0)


def test_all_unverified_or_not_run_runs_failure_retries():
    perturbed = [(0.1, None), (0.1, np.ones(2)), (1.0, None)]
    outcomes = [
        candidate(2.0, verdict="inconclusive"),
        candidate(1.0, verdict="rejected", name="best unverified"),
        candidate(3.0, verdict="inconclusive"),
        candidate(1.5, verdict="inconclusive"),
    ]
    (best, nll, retries), diag, calls, perturbed_from = loop(
        outcomes, perturbed, max_restarts=2
    )
    assert best.name == "best unverified" and nll == 1.0
    assert retries == 2 and len(perturbed_from) == 2
    assert all(np.array_equal(t, np.zeros(2)) for t in perturbed_from)
    assert len(calls) == 4  # two exploration starts ran, two retries
    assert diag.statuses == ("unverified", "not run", "unverified", "not run")
    assert diag.starts_attempted == 2 and diag.starts_not_run == 2
    assert diag.starts[1] is None and diag.starts[3] is None
    assert np.isnan(diag.objectives[1]) and np.isnan(diag.objectives[3])
    assert diag.verified_candidates == 0 and diag.runner_up_gap is None


def test_first_verified_failure_retry_ends_retries():
    outcomes = [candidate(2.0, verdict="inconclusive"), candidate(9.0, name="r")]
    (best, _, retries), _, calls, _ = loop(outcomes, [], max_restarts=5)
    assert best.name == "r" and retries == 1 and len(calls) == 2


def test_not_run_starts_are_never_candidates_and_nothing_usable_raises():
    with pytest.raises(RuntimeError, match=r"after 2 optimisation attempts \(4"):
        loop([candidate(np.nan), LinAlgError("x")], [(0.1, None)] * 4, max_restarts=1)


def test_single_start_keeps_historical_failure_message():
    with pytest.raises(RuntimeError) as info:
        loop([candidate(np.nan)] * 3, [], max_restarts=2)
    assert str(info.value) == (
        "optimizer.py: no finite, feasible candidate after 3 optimisation "
        "attempts. Last failure: verified"
    )


@pytest.mark.parametrize(
    ("values", "weight_sum", "groups", "gap"),
    [
        ([0.0], 1.0, 1, None),
        ([0.0, 0.5e-4, 2e-4, 2.5e-4], 1.0, 2, 0.5e-4),
        ([0.0, 0.5e-4, 2e-4, 2.5e-4], 10.0, 1, 0.5e-4),
        ([-3.0, -3.0 + 0.032 * 40], 40.0, 2, 0.032 * 40),
    ],
)
def test_distinct_objectives_and_runner_up_gap(values, weight_sum, groups, gap):
    outcomes = [candidate(v) for v in values[::-1]]
    _, diag, _, _ = loop(outcomes, starts(len(values)), weight_sum=weight_sum)
    assert diag.distinct_verified_objectives == groups
    if gap is None:
        assert diag.runner_up_gap is None
    else:
        assert diag.runner_up_gap == pytest.approx(gap, rel=1e-12)


# ---------------------------------------------------------------------------
# Start construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pins",
    [{}, {0: -1.0}, {2: 0.3}, {0: -1.0, 4: 2.0}, {1: 0.0, 3: 0.0}, {6: 0.4}],
)
def test_projection_is_monotone_and_holds_pins_exactly(pins):
    rng = np.random.default_rng(0)
    cm = build_constraint_matrices(5, total_params=7)
    for _ in range(200):
        t = opt._project_shift_start(rng.normal(0, 3, 7), 5, pins, cm)
        assert np.all(np.diff(t[:5]) >= 0.0)
        for index, value in pins.items():
            assert t[index] == value


@pytest.mark.parametrize("offset_scale", [0.0, 1.0, 50.0])
@pytest.mark.parametrize("scaled", [False, True])
def test_projection_satisfies_exponential_support_rows(offset_scale, scaled):
    rng = np.random.default_rng(1)
    n = 30
    X = rng.normal(size=(n, 2))
    offset = rng.normal(0.0, offset_scale, n) if offset_scale else None
    cm = build_constraint_matrices(
        4,
        total_params=4 + 1 + int(scaled),
        nonneg_lower=True,
        X=X[:, :1],
        offset=offset,
        q_s=int(scaled),
        X_scale=X[:, 1:] if scaled else None,
    )
    anchor = np.r_[np.linspace(0, 1, 4) + 60.0, np.zeros(1 + int(scaled))]
    for _ in range(100):
        t = opt._project_shift_start(anchor + rng.normal(0, 1, anchor.size), 4, {}, cm)
        assert primal_violation(t, cm, anchor) <= opt._START_FEASIBILITY_TOL


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    "name",
    [
        "plain",
        "covariates_pins",
        "bounds",
        "exponential_offset",
        "scaled_exponential",
        "interaction",
        "interaction_exponential",
    ],
)
def test_every_start_is_feasible_and_perturbs_every_free_entry(solver, name, data):
    kwargs, extra = design(name, data)
    checked = []
    real = opt.primal_violation

    def spy(theta, cm, anchor):
        value = real(theta, cm, anchor)
        checked.append((theta.copy(), value))
        return value

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "primal_violation", spy)
        result = fit(kwargs, solver=solver, search_budget=5, random_state=3, **extra)
    diag = result.search
    assert isinstance(diag, SearchDiagnostics)
    assert diag.budget == 5 and diag.radii == (0.0, 0.1, 0.1, 1.0, 1.0)
    assert diag.starts_attempted + diag.starts_not_run == 5
    assert diag.starts_not_run == 0
    assert diag.verified_candidates == diag.statuses.count("verified") >= 1
    pins = dict(extra.get("fixed_params", {}))
    if "lower" in extra:
        pins[0] = extra["lower"]
    if "upper" in extra:
        pins[kwargs["basis"].order] = extra["upper"]
    center = diag.starts[0]
    basis = kwargs["basis"]
    if isinstance(basis, InteractionBasis):
        blocks = [basis.n_params]
    else:
        X = kwargs.get("X")
        blocks = [basis.order + 1, X.shape[1] if X is not None else 0]
    edges = np.cumsum([0, *blocks, center.size - sum(blocks)])
    for start in diag.starts[1:]:
        # Projection can land single entries on an active boundary (a lifted
        # support floor), but every free block moves.
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            free = [i for i in range(lo, hi) if i not in pins]
            if free:
                assert np.any(start[free] != center[free])
        for index, value in pins.items():
            assert start[index] == value
    # Each start passed the gate's normalised rows far inside its 1e-8.
    for start in diag.starts[1:]:
        assert any(
            np.array_equal(t, start) and v <= opt._START_FEASIBILITY_TOL
            for t, v in checked
        )
    best = min(
        (v for v, s in zip(diag.objectives, diag.statuses) if s == "verified"),
    )
    assert -result.log_likelihood <= best + 1e-9 * max(1.0, abs(best))


def test_infeasible_draws_are_reported_as_not_run():
    """With θ_b[0] pinned at 0 and covariates of both signs, the support rows
    x_i·β ≥ 0 force β = 0, which no perturbed draw hits."""
    rng = np.random.default_rng(4)
    n = 30
    t = rng.exponential(1.0, n)
    X = np.r_[np.ones(n // 2), -np.ones(n - n // 2)][:, None]
    basis = BernsteinBasis(order=3, support=(0.0, float(t.max()) + 0.1))
    calls = []
    real = opt._restart_loop

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(kwargs["search"])
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "_restart_loop", spy)
        result = fit(
            dict(basis=basis, y=t, X=X, base_distribution="exponential"),
            solver="slsqp",
            lower=0.0,
            search_budget=5,
            random_state=1,
        )
    diag = result.search
    assert diag.statuses[1:] == ("not run",) * 4
    assert diag.starts[1:] == (None,) * 4
    assert diag.starts_attempted == 1 and diag.starts_not_run == 4
    assert np.isnan(diag.objectives[1:]).all()
    assert len(calls[0].records) == 5


@pytest.mark.parametrize("solver", SOLVERS)
def test_budget_one_records_a_single_start(solver, data):
    kwargs, _ = design("plain", data)
    result = fit(kwargs, solver=solver, random_state=0)
    diag = result.search
    assert diag.budget == 1 and diag.radii == (0.0,)
    assert diag.statuses == ("verified",) and diag.starts_not_run == 0
    assert diag.runner_up_gap is None and diag.distinct_verified_objectives == 1
    assert diag.objectives[0] == pytest.approx(-result.log_likelihood, rel=1e-12)


def test_budget_one_draws_nothing_before_failure_retries(data):
    """K = 1 leaves the RNG to the failure retries, as before the search."""
    kwargs, _ = design("plain", data)
    seen = []
    real = opt._perturb_and_project

    def spy(theta, *args, **kwargs):
        seen.append(args[1].bit_generator.state["state"]["state"])
        return real(theta, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "_perturb_and_project", spy)
        fit(kwargs, solver="slsqp", max_iter=2, max_restarts=2, random_state=9)
    fresh = np.random.default_rng(9).bit_generator.state["state"]["state"]
    assert seen and seen[0] == fresh


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["covariates_pins", "interaction"])
def test_explicit_seed_replays_bit_identically(solver, name, data):
    kwargs, extra = design(name, data)
    first = fit(kwargs, solver=solver, search_budget=5, random_state=17, **extra)
    second = fit(kwargs, solver=solver, search_budget=5, random_state=17, **extra)
    assert_array_equal(first.theta, second.theta)
    for a, b in zip(first.search.starts, second.search.starts, strict=True):
        assert_array_equal(a, b)
    assert first.search.objectives == second.search.objectives


@pytest.mark.parametrize("solver", SOLVERS)
def test_recorded_seed_of_unseeded_search_replays(solver, data):
    kwargs, extra = design("covariates_pins", data)
    first = fit(kwargs, solver=solver, search_budget=5, **extra)
    assert isinstance(first.random_seed, int)
    replay = fit(
        kwargs,
        solver=solver,
        search_budget=5,
        random_state=first.random_seed,
        **extra,
    )
    assert_array_equal(first.theta, replay.theta)
    for a, b in zip(first.search.starts, replay.search.starts, strict=True):
        assert_array_equal(a, b)


def test_different_seeds_draw_different_starts(data):
    kwargs, _ = design("plain", data)
    a = fit(kwargs, search_budget=3, random_state=1).search.starts
    b = fit(kwargs, search_budget=3, random_state=2).search.starts
    assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[1], b[1])


# ---------------------------------------------------------------------------
# Callers
# ---------------------------------------------------------------------------


def test_profile_refits_run_a_single_start(data):
    calls = []
    real = opt._optimize

    def spy(*args, config=None, **kwargs):
        calls.append(config)
        return real(*args, config=config, **kwargs)

    model = MLT(
        order=3,
        support=(0.0, 1.0),
        optimizer_config=OptimizerConfig(search_budget=5, random_state=0),
    ).fit(data.y, X=data.X[:, :1])
    assert model.result_.search.budget == 5
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("mltpy.model._optimize", spy)
        model.confint(type="profile", parm=[4])
    assert calls and all(c.search_budget == 1 for c in calls)
    assert all(c.fixed_params is not None for c in calls)
