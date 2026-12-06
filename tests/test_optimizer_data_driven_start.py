"""The data-driven start of truncated fits (ADR 0013, #239).

R's ``mlt:::.mlt_start`` is a constrained least-squares fit of the model
matrix to the base quantiles of the responses' weighted ECDF, minus the
offset. Truncated fits whose positive-weight responses are all exact start
from it; every other fit keeps the linear start.
"""

import json
import pathlib
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

import mltpy.optimizer as opt
from mltpy._convergence import primal_violation
from mltpy.basis import BernsteinBasis
from mltpy.constraints import build_constraint_matrices
from mltpy.likelihood import _get_dist
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

SOLVERS = ["auglag", "slsqp", "trust-constr"]
REFERENCE = pathlib.Path(__file__).parent.parent / "reference" / "mlt_start"
EPS_ROOT = float(np.sqrt(np.finfo(np.float64).eps))


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def truncated(y, lower=0.01, upper=0.99):
    n = len(y)
    return CensoredData(
        exact=y.copy(),
        lower=y.copy(),
        upper=y.copy(),
        trunc_lower=None if lower is None else np.full(n, lower),
        trunc_upper=None if upper is None else np.full(n, upper),
    )


@pytest.fixture
def data():
    rng = np.random.default_rng(239)
    n = 40
    X = rng.normal(size=(n, 2))
    y = np.clip(0.5 + 0.1 * X[:, 0] + 0.15 * rng.normal(size=n), 0.05, 0.95)
    t = rng.exponential(np.exp(0.3 * X[:, 0]))
    return SimpleNamespace(
        y=y,
        X=X,
        t=t,
        w=rng.uniform(0.5, 2.0, n),
        offset=rng.uniform(0.0, 0.3, n),
        basis=BernsteinBasis(order=4, support=(0.0, 1.0)),
        basis_t=BernsteinBasis(order=4, support=(0.0, float(t.max()) + 0.1)),
    )


class _Stop(Exception):
    """Raised by the spy once the start and the search set are recorded."""


def package_start(kwargs, **config):
    """The first start and the exploration starts ``_optimize`` hands over."""
    seen = {}

    def spy(theta_init, cfg, perturb_fn, *args, search=None, **kw):
        seen["start"] = theta_init.copy()
        seen["perturbed"] = [
            (r, None if s is None else s.copy()) for r, s in search.perturbed
        ]
        raise _Stop

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "_restart_loop", spy)
        with pytest.raises(_Stop):
            optimize(config=OptimizerConfig(**config), **kwargs)
    return seen["start"], seen["perturbed"]


def fit(kwargs, **config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optimize(config=OptimizerConfig(**config), **kwargs)


def linear_start(p, X=None, **kw):
    return opt._initial_theta(p, X, **kw)


def pre_lift(kwargs, link="normal"):
    """The port's least-squares solution for an ``optimize`` design."""
    return opt._data_driven_start(
        kwargs["basis"],
        kwargs["y"],
        kwargs.get("X"),
        kwargs.get("weights"),
        kwargs.get("offset"),
        _get_dist(link),
    )


def exponential_kwargs(data, **extra):
    t = data.t
    y = CensoredData(
        exact=t.copy(),
        lower=t.copy(),
        upper=t.copy(),
        trunc_upper=np.full(len(t), float(t.max()) + 0.05),
    )
    return dict(
        basis=data.basis_t,
        y=y,
        X=data.X[:, :1],
        offset=data.offset,
        base_distribution="exponential",
        **extra,
    )


# ---------------------------------------------------------------------------
# R reference
# ---------------------------------------------------------------------------


def _reference_cases():
    return sorted(REFERENCE.glob("*.json"))


@pytest.mark.parametrize("path", _reference_cases(), ids=lambda p: p.stem)
def test_matches_r_mlt_start(path):
    """The pre-lift start equals R's ``.mlt_start`` (all seven links)."""
    case = json.loads(path.read_text())
    given = case["input"]
    y = np.asarray(given["y"], dtype=float)
    X = None if given["X"] is None else np.asarray(given["X"], dtype=float)
    if X is not None and X.ndim == 1:
        X = X[:, None]
    theta = opt._data_driven_start(
        BernsteinBasis(order=given["order"], support=tuple(given["support"])),
        CensoredData.from_exact(y),
        X,
        None if given["weights"] is None else np.asarray(given["weights"], float),
        None if given["offset"] is None else np.asarray(given["offset"], float),
        _get_dist(given["link"]),
    )
    r_ref = np.asarray(case["expected"]["start"], dtype=float)
    assert_allclose(theta, r_ref, rtol=1e-6, atol=1e-10)


def test_reference_covers_every_link_and_design_feature():
    inputs = [json.loads(p.read_text())["input"] for p in _reference_cases()]
    assert {i["link"] for i in inputs} == set(opt.BaseDistribution.__args__)
    assert any(i["X"] is None for i in inputs) and any(i["X"] for i in inputs)
    assert any(i["weights"] and 0.0 in i["weights"] for i in inputs)
    assert any(i["offset"] for i in inputs)
    assert any(len(set(i["y"])) < len(i["y"]) for i in inputs)
    assert any(i["trunc_lower"] for i in inputs)


# ---------------------------------------------------------------------------
# The least squares
# ---------------------------------------------------------------------------


def test_weighted_ecdf_maximum_is_exactly_one_on_tied_weighted_data():
    rng = np.random.default_rng(0)
    y = np.round(rng.normal(size=500), 1)
    w = rng.uniform(0.0, 1.0, 500)
    order = np.argsort(np.unique(y, return_inverse=True)[1], kind="stable")
    # Precondition: summing in another order does not give the last cumsum.
    assert np.sum(w) != np.cumsum(w[order])[-1]
    p = opt._weighted_ecdf(y, w)
    top = y == y.max()
    assert np.all(p[top] == 1.0) and np.all(p[~top] < 1.0)
    # Tied responses share one value: the weight share at or below it.
    for value in np.unique(y)[:5]:
        assert np.all(p[y == value] == p[y == value][0])
        assert p[y == value][0] == pytest.approx(w[y <= value].sum() / w.sum())


@pytest.mark.parametrize("link", ["normal", "min_extreme_value", "exponential"])
def test_solution_satisfies_the_kkt_conditions(link, data):
    """Stationarity, primal and dual feasibility, complementarity in δ."""
    y = data.t if link == "exponential" else data.y
    basis = data.basis_t if link == "exponential" else data.basis
    X, w, off = data.X, data.w, data.offset
    theta = opt._data_driven_start(
        basis, CensoredData.from_exact(y), X, w, off, _get_dist(link)
    )
    p = basis.order + 1
    # Independent quantiles from scipy, not from DistOps.ppf_log_p.
    ppf = {
        "normal": stats.norm.ppf,
        "min_extreme_value": stats.gumbel_l.ppf,
        "exponential": stats.expon.ppf,
    }[link]
    pstart = opt._weighted_ecdf(y, w)
    Z = ppf(pstart) - off
    keep = np.isfinite(Z)
    M = np.hstack([basis.evaluate(y), X])[keep]
    G = M.T @ (w[keep] * (M @ theta - Z[keep])) + 1e-8 * theta
    T = np.eye(theta.size)
    T[:p, :p] = np.tril(np.ones((p, p)))
    g = T.T @ G  # gradient in the increments δ = T⁻¹ θ
    delta = np.diff(theta[:p], prepend=0.0)
    # Differencing θ_b rounds at the scale of its entries.
    rounding = 8 * np.finfo(np.float64).eps * np.abs(theta[:p]).max()
    scale = np.abs(M.T @ (w[keep] * Z[keep])).max()
    bounded = np.arange(theta.size)[1:p]
    free = np.setdiff1d(np.arange(theta.size), bounded)
    assert np.all(delta[1:] >= EPS_ROOT - rounding)
    assert np.abs(g[free]).max() <= 1e-9 * scale
    at_bound = delta[1:] <= EPS_ROOT + rounding
    assert np.all(g[bounded][at_bound] >= -1e-9 * scale)
    assert np.abs(g[bounded][~at_bound]).max(initial=0.0) <= 1e-9 * scale
    assert at_bound.any()  # the design has an active monotone row


@pytest.mark.parametrize("y", [np.full(10, 0.5), np.array([0.3])], ids=["tied", "n1"])
def test_no_finite_quantile_gives_no_start(y, data):
    """All responses tied, or one response: every ECDF value is 1."""
    theta = opt._data_driven_start(
        data.basis, CensoredData.from_exact(y), None, None, None, _get_dist("normal")
    )
    assert theta is None


@pytest.mark.parametrize("y", [np.full(10, 0.5), np.array([0.3])], ids=["tied", "n1"])
def test_no_finite_quantile_falls_back_to_the_linear_start(y, data):
    start, perturbed = package_start(dict(basis=data.basis, y=truncated(y)))
    assert_array_equal(start, linear_start(5))
    assert [r for r, _ in perturbed] == [0.1, 0.1, 1.0, 1.0]


def test_zero_weight_rows_contribute_nothing(data):
    """A zero-weight row changes neither the ECDF nor the least squares."""
    w = data.w.copy()
    w[[0, 7]] = 0.0
    full = opt._data_driven_start(
        data.basis,
        CensoredData.from_exact(data.y),
        data.X,
        w,
        data.offset,
        _get_dist("logistic"),
    )
    keep = w > 0
    dropped = opt._data_driven_start(
        data.basis,
        CensoredData.from_exact(data.y[keep]),
        data.X[keep],
        w[keep],
        data.offset[keep],
        _get_dist("logistic"),
    )
    assert_allclose(full, dropped, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Pins and exponential support rows
# ---------------------------------------------------------------------------


def test_pins_hold_exactly(data):
    kwargs = dict(basis=data.basis, y=truncated(data.y), X=data.X)
    config = dict(lower=-3.0, fixed_params={2: 0.25, 5: 0.2})
    start, perturbed = package_start(kwargs, **config)
    assert start[0] == -3.0 and start[2] == 0.25 and start[5] == 0.2
    assert np.all(np.diff(start[:5]) >= 0.0)
    linear = linear_start(5, data.X, lower=-3.0)
    assert not np.allclose(start, linear)
    assert perturbed[0][0] == 0.0
    # #246: the pinned linear start [-3, -2.75, 0.25, -2.25, -2] is not
    # monotone, so it is projected: θ_b sorted and clipped to the pin
    # envelope, which lifts θ3 and θ4 onto the pin at θ2.
    expected_linear = linear.copy()
    expected_linear[[2, 3, 4, 5]] = [0.25, 0.25, 0.25, 0.2]
    assert_array_equal(perturbed[0][1], expected_linear)
    for _, s in perturbed[1:]:
        assert s[0] == -3.0 and s[2] == 0.25 and s[5] == 0.2
    result = fit(kwargs, **config)
    assert result.theta[0] == -3.0 and result.theta[5] == 0.2
    assert result.theta[2] == pytest.approx(0.25, abs=1e-12)


def test_exponential_support_rows_hold_after_the_lift(data):
    kwargs = exponential_kwargs(data)
    raw = pre_lift(kwargs, "exponential")
    cm = build_constraint_matrices(
        5, total_params=6, nonneg_lower=True, X=data.X[:, :1], offset=data.offset
    )
    anchor = linear_start(5, data.X[:, :1], support_floor=0.0)
    assert primal_violation(raw, cm, anchor) > 0.0  # the lift is needed
    start, _ = package_start(kwargs)
    assert primal_violation(start, cm, anchor) <= 1e-12
    # A parallel lift of θ_b: increments and β are R's.
    assert_allclose(np.diff(start[:5]), np.diff(raw[:5]), rtol=1e-12, atol=1e-15)
    assert start[5] == raw[5]
    slack = cm.A_ineq @ start - cm.b_ineq
    assert slack.min() == pytest.approx(0.0, abs=1e-12)


def test_infeasible_projection_falls_back_to_the_linear_start(data):
    """A θ_b pin stops the support lift; R's start then breaks a support row."""
    kwargs = exponential_kwargs(data)
    upper = 6.0
    raw = pre_lift(kwargs, "exponential")
    assert raw[0] + (data.X[:, 0] * raw[5]).min() < -data.offset.max()
    start, perturbed = package_start(kwargs, upper=upper)
    floor = opt._support_floor(True, data.offset)
    assert_array_equal(
        start, linear_start(5, data.X[:, :1], upper=upper, support_floor=floor)
    )
    assert [r for r, _ in perturbed] == [0.1, 0.1, 1.0, 1.0]


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def test_covered_fit_starts_from_the_data_driven_start(data):
    kwargs = dict(
        basis=data.basis,
        y=truncated(data.y),
        X=data.X,
        weights=data.w,
        offset=data.offset,
    )
    start, _ = package_start(kwargs)
    assert_array_equal(start, pre_lift(kwargs))


def test_zero_weight_censored_row_does_not_stop_coverage(data):
    y = truncated(data.y)
    y.exact[3] = np.nan
    y.upper[3] = np.inf
    w = np.ones(len(data.y))
    w[3] = 0.0
    kwargs = dict(basis=data.basis, y=y, weights=w, censoring=CensoringType.RIGHT)
    start, _ = package_start(kwargs)
    assert_array_equal(start, pre_lift(kwargs))


@pytest.mark.parametrize("where", ["censored_truncated", "untruncated", "exact_array"])
def test_other_fits_keep_the_linear_start(where, data):
    if where == "censored_truncated":
        y = CensoredData.left_truncated(
            data.y, np.full(len(data.y), 0.01), censored=data.y > 0.8
        )
        kwargs = dict(basis=data.basis, y=y, censoring=CensoringType.RIGHT)
    elif where == "untruncated":
        kwargs = dict(basis=data.basis, y=CensoredData.from_exact(data.y))
    else:
        kwargs = dict(basis=data.basis, y=data.y)
    start, perturbed = package_start(kwargs, search_budget=3)
    assert_array_equal(start, linear_start(5))
    assert [r for r, _ in perturbed] == [0.1, 0.1]


def test_scaled_fits_are_not_routed(data):
    y = truncated(data.y)
    assert opt._uses_data_driven_start(y, None, None)
    assert not opt._uses_data_driven_start(y, None, data.X[:, :1])


# ---------------------------------------------------------------------------
# Search set
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("budget", "radii"),
    [(1, ()), (2, (0.0,)), (5, (0.0, 0.1, 0.1, 1.0)), (6, (0.0, 0.1, 0.1, 1.0, 1.0))],
)
def test_search_set_order_and_radii(budget, radii, data):
    kwargs = dict(basis=data.basis, y=truncated(data.y), X=data.X)
    start, perturbed = package_start(kwargs, search_budget=budget, random_state=4)
    dd = pre_lift(kwargs)
    assert_array_equal(start, dd)
    assert tuple(r for r, _ in perturbed) == radii
    if budget > 1:
        assert_array_equal(perturbed[0][1], linear_start(5, data.X))
    # Perturbations are drawn around the data-driven start from the child
    # stream, the radius cycle taken from its beginning.
    cm = build_constraint_matrices(5, total_params=7)
    child = opt._exploration_rng(np.random.default_rng(4), budget)
    expected = opt._draw_starts(
        dd,
        budget - 1,
        child,
        lambda t: opt._project_shift_start(t, 5, {}, cm),
        lambda t: primal_violation(t, cm, dd) <= opt._START_FEASIBILITY_TOL,
    )
    for (r, s), (r_exp, s_exp) in zip(perturbed[1:], expected, strict=True):
        assert r == r_exp
        assert_array_equal(s, s_exp)


@pytest.mark.parametrize("solver", SOLVERS)
def test_default_search_records_every_start(solver, data):
    kwargs = dict(basis=data.basis, y=truncated(data.y), X=data.X)
    result = fit(kwargs, solver=solver)
    diag = result.search
    assert diag.budget == 5 and diag.radii == (0.0, 0.0, 0.1, 0.1, 1.0)
    assert_array_equal(diag.starts[0], pre_lift(kwargs))
    assert_array_equal(diag.starts[1], linear_start(5, data.X))
    assert diag.starts_attempted == 5
    replay = fit(kwargs, solver=solver)
    assert_array_equal(result.theta, replay.theta)
    for a, b in zip(diag.starts, replay.search.starts, strict=True):
        assert_array_equal(a, b)


def test_failure_retries_perturb_the_data_driven_start(data):
    kwargs = dict(basis=data.basis, y=truncated(data.y), X=data.X)
    perturbed_from = []
    real = opt._perturb_and_project

    def spy(theta, *args, **kw):
        perturbed_from.append(theta.copy())
        return real(theta, *args, **kw)

    unverified = {
        "verdict": "inconclusive",
        "reason": "forced",
        "primal_violation": 0.0,
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "_perturb_and_project", spy)
        mp.setattr(opt, "_verify_point", lambda *a, **k: unverified)
        result = fit(kwargs, solver="slsqp", search_budget=2, max_restarts=2)
    assert result.n_restarts == 2 and len(perturbed_from) == 2
    for theta in perturbed_from:
        assert_array_equal(theta, pre_lift(kwargs))


def test_caller_supplied_start_adds_no_linear_start(data):
    kwargs = dict(basis=data.basis, y=truncated(data.y))
    given = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    seen = {}
    real = opt._restart_loop

    def spy(theta_init, *args, search=None, **kw):
        seen["start"] = theta_init.copy()
        seen["radii"] = [r for r, _ in search.perturbed]
        return real(theta_init, *args, search=search, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opt, "_restart_loop", spy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt._optimize(config=OptimizerConfig(), theta_start=given, **kwargs)
    assert_array_equal(seen["start"], given)
    assert seen["radii"] == [0.1, 0.1, 1.0, 1.0]
