"""Search budget K: exploration starts, ordering, diagnostics and replay (#208)."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.linalg import LinAlgError
from numpy.testing import assert_array_equal

import mltpy._rows as rows_module
import mltpy.optimizer as opt
from mltpy import MLT, CompetingSolutionsWarning, SearchDiagnostics
from mltpy._convergence import primal_violation
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.constraints import build_constraint_matrices
from mltpy.likelihood import negative_log_likelihood
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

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


def test_default_budget_and_seed_are_auto():
    """K and the seed resolve per fit from truncation (#209)."""
    config = OptimizerConfig()
    assert config.search_budget == "auto" and config.random_state == "auto"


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
    x_i·β ≥ 0 force β = 0, which no perturbed draw hits.

    Since #262 (ADR 0010 Decision 10) optimize() pins such a forced β, so
    every draw is feasible. Forcing is switched off here to keep a design
    whose draws are infeasible for the search bookkeeping under test.
    """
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
        mp.setattr(rows_module, "_forced_coefficients", lambda *args: {})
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
    # The record holds the start's candidate, after any polish (#228).
    assert diag.objectives[0] == -result.log_likelihood


def test_auglag_search_records_judge_each_polished_candidate(data):
    """#228: every auglag start is polished before it is recorded and ranked.

    Each record's objective is the original NLL of that start's candidate,
    which the active-set polish moved off auglag's raw point, and the
    returned fit is the lowest of them.
    """
    kwargs, _ = design("covariates_pins", data)
    pins = dict(fixed_params={2: 0.1, 6: -0.2})
    produced = []
    real = opt._restart_loop

    def spy(theta_init, config, perturb_fn, run_fn, *args, **kw):
        def run(theta):
            out = run_fn(theta)
            produced.append(out)
            return out

        return real(theta_init, config, perturb_fn, run, *args, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "_restart_loop", spy)
        result = fit(kwargs, search_budget=5, random_state=3, **pins)
    diag = result.search
    assert diag.statuses == ("verified",) * 5 and len(produced) == 5
    assert all("active-set polish" in r.message for r in produced)
    for candidate, value in zip(produced, diag.objectives, strict=True):
        theta = candidate.theta
        assert theta[2] == 0.1 and theta[6] == -0.2  # polished pins are exact
        nll = negative_log_likelihood(theta, kwargs["basis"], kwargs["y"], kwargs["X"])
        assert value == pytest.approx(nll, rel=1e-14)
    assert -result.log_likelihood == min(diag.objectives)
    assert diag.distinct_verified_objectives == 1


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


@pytest.mark.parametrize("name", ["plain", "interaction"])
def test_failure_retries_do_not_depend_on_the_budget(name, data):
    """Starts draw from a spawned stream; retries keep the seed's own (#209).

    The failure retries after K = 5 unverified starts are the K = 1 retries,
    so a search never loses a retry that the single-start fit would make.
    """
    kwargs, extra = design(name, data)
    real = opt._restart_loop
    retries = {}
    for budget in (1, 5):
        seen = []

        def spy(theta_init, config, perturb_fn, *args, seen=seen, **kw):
            def recorded(theta):
                out = perturb_fn(theta)
                seen.append(out.copy())
                return out

            return real(theta_init, config, recorded, *args, **kw)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(opt, "_restart_loop", spy)
            fit(
                kwargs,
                solver="slsqp",
                max_iter=2,
                max_restarts=2,
                search_budget=budget,
                random_state=9,
                **extra,
            )
        retries[budget] = seen
    assert len(retries[1]) == len(retries[5]) == 2
    for a, b in zip(retries[1], retries[5], strict=True):
        assert_array_equal(a, b)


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


# ---------------------------------------------------------------------------
# Truncated default (#209)
# ---------------------------------------------------------------------------

# Lower verified F = NLL / n of the witness (#180, basins.json).
WITNESS_F = -0.335036629398
# Upper verified basin auglag and SLSQP reach from the linear start alone.
WITNESS_SHALLOW_F = -0.302663677622


def truncated(y, lower=0.01, upper=0.99):
    n = len(y)
    return CensoredData(
        exact=y.copy(),
        lower=y.copy(),
        upper=y.copy(),
        trunc_lower=None if lower is None else np.full(n, lower),
        trunc_upper=None if upper is None else np.full(n, upper),
    )


@pytest.fixture(scope="module")
def witness():
    """``features_27_s1`` of the mandatory solver corpus, rebuilt from its seed.

    Covariate-free, two-sided truncation at ``[0.01, 0.99]``, offset 0.3,
    normal link, Bernstein order 4. It has two certified regular local minima
    (``research/solver-mandatory-corpus/basins.json``).
    """
    rng = np.random.default_rng(1)
    n = 100
    X = rng.normal(size=(n, 2)) * 0.5
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
    return SimpleNamespace(y=truncated(0.05 + 0.9 * latent), offset=np.full(n, 0.3))


def fit_witness(witness, solver, **config):
    model = MLT(
        order=4,
        support=(0.0, 1.0),
        optimizer_config=OptimizerConfig(solver=solver, **config),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(witness.y, offset=witness.offset)
    competing = [w for w in caught if w.category is CompetingSolutionsWarning]
    return model.result_, -model.result_.log_likelihood / 100, competing


def truncated_kwargs(data, lower=0.01, upper=0.99):
    basis = BernsteinBasis(order=4, support=(0.0, 1.0))
    return dict(basis=basis, y=truncated(data.y, lower, upper))


@pytest.mark.parametrize(("lower", "upper"), [(0.01, 0.99), (0.01, None), (None, 0.99)])
def test_truncated_fit_defaults_to_five_starts(lower, upper, data):
    result = fit(truncated_kwargs(data, lower, upper))
    assert result.search.budget == 5
    # ADR 0013: the data-driven start, the linear start, three perturbations.
    assert result.search.radii == (0.0, 0.0, 0.1, 0.1, 1.0)


@pytest.mark.parametrize(
    "name", ["plain", "covariates_pins", "exponential_offset", "interaction"]
)
def test_untruncated_fit_defaults_to_one_start(name, data):
    kwargs, extra = design(name, data)
    assert fit(kwargs, **extra).search.budget == 1


def test_censored_untruncated_fit_defaults_to_one_start(data):
    b = BernsteinBasis(order=4, support=(0.0, 1.0))
    y = CensoredData.right_censored(data.y, data.y > 0.8)
    result = fit(dict(basis=b, y=y, censoring=CensoringType.RIGHT))
    assert result.search.budget == 1


@pytest.mark.parametrize("where", ["infinite", "zero_weight"])
def test_truncation_without_a_normaliser_is_not_covered(where, data):
    """Infinite bounds, or finite bounds only on zero-weight rows, keep F convex."""
    b = BernsteinBasis(order=4, support=(0.0, 1.0))
    n = len(data.y)
    weights = None
    if where == "infinite":
        y = truncated(data.y, -np.inf, np.inf)
    else:
        lower = np.full(n, -np.inf)
        lower[0] = 0.01
        y = CensoredData(
            exact=data.y.copy(),
            lower=data.y.copy(),
            upper=data.y.copy(),
            trunc_lower=lower,
        )
        weights = np.ones(n)
        weights[0] = 0.0
    result = fit(dict(basis=b, y=y, weights=weights))
    assert result.search.budget == 1


@pytest.mark.parametrize("budget", [1, 3])
def test_explicit_budget_overrides_the_truncated_default(budget, data):
    result = fit(truncated_kwargs(data), search_budget=budget)
    assert result.search.budget == budget


@pytest.mark.parametrize("solver", SOLVERS)
def test_truncated_default_seed_is_fixed_and_replays(solver, data):
    kwargs = truncated_kwargs(data)
    first = fit(kwargs, solver=solver)
    second = fit(kwargs, solver=solver)
    assert first.random_seed == opt._DEFAULT_SEARCH_SEED
    assert_array_equal(first.theta, second.theta)
    for a, b in zip(first.search.starts, second.search.starts, strict=True):
        assert_array_equal(a, b)
    explicit = fit(kwargs, solver=solver, random_state=opt._DEFAULT_SEARCH_SEED)
    assert_array_equal(first.theta, explicit.theta)


def test_explicit_none_seed_draws_and_records_on_a_truncated_fit(data):
    kwargs = truncated_kwargs(data)
    first = fit(kwargs, solver="slsqp", random_state=None)
    second = fit(kwargs, solver="slsqp", random_state=None)
    assert isinstance(first.random_seed, int)
    assert first.random_seed != second.random_seed
    replay = fit(kwargs, solver="slsqp", random_state=first.random_seed)
    assert_array_equal(first.theta, replay.theta)
    for a, b in zip(first.search.starts, replay.search.starts, strict=True):
        assert_array_equal(a, b)


def test_untruncated_auto_seed_is_drawn_and_recorded(data):
    kwargs, _ = design("plain", data)
    seeds = {fit(kwargs).random_seed for _ in range(3)}
    assert all(isinstance(s, int) for s in seeds) and len(seeds) == 3


@pytest.mark.parametrize("seed", ["fixed", "", "AUTO"])
def test_unknown_random_state_string_raises_type_error(seed, data):
    kwargs, _ = design("plain", data)
    with pytest.raises(TypeError, match="random_state must be"):
        fit(kwargs, random_state=seed)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["plain", "covariates_pins", "interaction"])
def test_untruncated_default_is_the_single_start_fit(solver, name, data):
    """Convex fits keep one start: the result equals an explicit K = 1 fit."""
    kwargs, extra = design(name, data)
    default = fit(kwargs, solver=solver, **extra)
    single = fit(kwargs, solver=solver, search_budget=1, random_state=0, **extra)
    assert default.search.budget == 1 and default.n_restarts == 0
    assert_array_equal(default.theta, single.theta)
    assert default.n_iter == single.n_iter


@pytest.mark.parametrize("solver", SOLVERS)
def test_witness_default_verifies_the_lower_basin(witness, solver):
    """ADR 0013: from the data-driven start every solver verifies −0.335037.

    The default (K = 5) is also no worse than the data-driven start alone
    (K = 1), ADR 0007's former SLSQP criterion, now the full witness
    criterion.
    """
    single, F1, _ = fit_witness(witness, solver, search_budget=1)
    result, F, competing = fit_witness(witness, solver)
    assert single.converged and result.converged
    assert single.search.radii == (0.0,)
    assert F1 == pytest.approx(WITNESS_F, abs=1e-8)
    assert F == pytest.approx(WITNESS_F, abs=1e-8)
    assert F <= F1 + 1e-12
    diag = result.search
    assert diag.budget == 5 and diag.radii == (0.0, 0.0, 0.1, 0.1, 1.0)
    verified = [o for o, s in zip(diag.objectives, diag.statuses) if s == "verified"]
    assert -result.log_likelihood == pytest.approx(min(verified), rel=1e-12)
    assert len(competing) == (1 if diag.distinct_verified_objectives >= 2 else 0)
    if competing:
        message = str(competing[0].message)
        assert "competing local minima or weakly identified directions" in message


def test_witness_auglag_polish_rescues_an_unusable_linear_start_attempt(witness):
    """auglag's raw point from the linear start ends infeasible (#224, #228).

    With K = 1 from the linear start (passed as the start, which adds no
    linear start to the set), the raw point violates monotonicity rows by
    6.4e-6, so it is unusable. Since #228 its polish is a candidate: it
    restores the violated rows, settles and verifies the shallow basin, so no
    failure retry runs. Before #228 all four attempts were unusable and the
    fit raised.
    """
    basis = BernsteinBasis(order=4, support=(0.0, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = opt._optimize(
            basis,
            witness.y,
            offset=witness.offset,
            config=OptimizerConfig(solver="auglag", search_budget=1),
            theta_start=opt._initial_theta(5, None),
        )
    assert single.converged and single.n_restarts == 0
    assert single.raw_success is False
    assert "active-set polish" in single.solver_message
    assert -single.log_likelihood / 100 == pytest.approx(WITNESS_SHALLOW_F, abs=1e-8)


def test_no_competing_warning_with_one_verified_objective(data):
    model = MLT(
        order=3,
        support=(0.0, 1.0),
        optimizer_config=OptimizerConfig(search_budget=5, random_state=0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompetingSolutionsWarning)
        model.fit(data.y, X=data.X[:, :1])
    assert model.result_.search.distinct_verified_objectives == 1


@pytest.mark.parametrize(
    ("objectives", "warns"),
    [
        ((-10.0, -10.0, -9.0), True),  # repeated best basin; runner-up gap 0
        ((-10.0, -10.0 + 5e-5, np.nan), False),  # one basin within 1e-4
    ],
)
def test_competing_warning_follows_distinct_objectives(objectives, warns, data):
    real = opt.optimize

    def patched(*args, **kwargs):
        result = real(*args, **kwargs)
        records = [
            (0.0, None, "verified" if np.isfinite(o) else "unusable", o)
            for o in objectives
        ]
        result.search = opt._Search(weight_sum=1.0, records=records).diagnostics()
        return result

    model = MLT(order=3, support=(0.0, 1.0))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("mltpy.model.optimize", patched)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(data.y)
    competing = [w for w in caught if w.category is CompetingSolutionsWarning]
    assert len(competing) == (1 if warns else 0)
    if warns:
        # Gap 1 nat over the fit's total weight n = 40.
        assert "lies 0.025 nats per unit weight above" in str(competing[0].message)


R_TRUNC = ["ll_trunc_y", "ll_trunc_event", "ll_trunc_lower", "ll_trunc_ll"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_r_left_truncated_fixture_default_matches_or_beats_r(solver):
    """Parity rule (#184 decision 9): match R or a strictly lower verified NLL."""
    import pathlib

    ref = pathlib.Path(__file__).parent.parent / "reference"
    y, event, lower, ll_r = (np.loadtxt(ref / f"{name}.txt") for name in R_TRUNC)
    cd = CensoredData.left_truncated(y, lower, censored=event == 0)
    model = MLT(
        order=4,
        support=(0.0, 1.0),
        censoring=CensoringType.RIGHT,
        optimizer_config=OptimizerConfig(solver=solver),
    ).fit(cd)
    result = model.result_
    assert result.converged and result.search.budget == 5
    ll = result.log_likelihood
    matches = np.isclose(ll, float(ll_r), rtol=1e-6, atol=1e-10)
    assert matches or ll > float(ll_r), (ll, float(ll_r))
