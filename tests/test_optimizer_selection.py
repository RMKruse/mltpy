"""Restart and polish selection uses verified convergence, feasibility, then NLL."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import OptimizeResult

import mltpy.optimizer as opt
from mltpy._auglag import AugLagResult
from mltpy._polish import PolishProblem, PolishResult
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.likelihood import negative_log_likelihood


def evidence(verdict, primal=0.0):
    return {"verdict": verdict, "primal_violation": primal, "reason": verdict}


@pytest.mark.parametrize("raw_success", [False, True])
@pytest.mark.parametrize("bad", ["unverified", "infeasible", "nonfinite", "sentinel"])
def test_verified_beats_cheaper_attempt_and_raw_status_does_not_stop(bad, raw_success):
    cheap = SimpleNamespace(
        fun=-100.0,
        nll=np.inf if bad in ("nonfinite", "sentinel") else -10.0,
        success=True,
        verification=evidence("rejected", 2e-8 if bad == "infeasible" else 0.0),
    )
    good = SimpleNamespace(
        fun=999.0, nll=10.0, success=raw_success, verification=evidence("verified")
    )
    attempts = iter([cheap, good])
    best, value, retries = opt._restart_loop(
        np.zeros(1),
        opt.OptimizerConfig(max_restarts=4),
        lambda t: t,
        lambda t: next(attempts),
        lambda r: r.success,
        lambda r: r.nll,
        verification_fn=lambda r: r.verification,
    )
    assert best is good and value == 10.0 and retries == 1
    assert best.success is raw_success


def test_ranking_uses_lowest_original_nll_within_each_validity_class():
    candidates = [
        (1.0, evidence("verified")),
        (2.0, evidence("verified")),
        (-2.0, evidence("inconclusive")),
        (-3.0, evidence("rejected")),
        (-10.0, evidence("rejected", 2e-8)),
        (-np.inf, evidence("verified")),
        (np.nan, evidence("verified")),
        (-20.0, evidence("inconclusive", np.nan)),
    ]
    assert min(candidates, key=lambda c: opt._candidate_rank(*c)) is candidates[0]
    assert min(candidates[2:], key=lambda c: opt._candidate_rank(*c)) is candidates[3]


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("verified", [False, True])
def test_all_routes_stop_only_on_verification(
    solver, interaction, verified, monkeypatch
):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    basis, X = BernsteinBasis(1, (0.0, 1.0)), None
    start = np.array([0.0, 1.0])
    optimum = np.array([-y.mean(), 1 - y.mean()]) / y.std()
    if interaction:
        basis = InteractionBasis(basis, OneHotBasis(K=2))
        X = np.repeat([0.0, 1.0], len(y))[:, None]
        y = np.tile(y, 2)
        start, optimum = np.repeat(start, 2), np.repeat(optimum, 2)
    points = [start, optimum if verified else start + 0.1, start]
    seen = []

    def run(*args, **kwargs):
        i = len(seen)
        seen.append(i)
        if solver == "auglag":
            return AugLagResult(
                points[i].copy(),
                0.0,
                1,
                1,
                i == 0,
                0.0,
                f"raw attempt {i}",
                np.zeros(0),
                np.zeros(len(start) // 2),
                1.0,
            )
        return OptimizeResult(
            x=points[i].copy(),
            fun=0.0,
            nit=1,
            success=i == 0,
            status=0 if i == 0 else 8,
            message=f"raw attempt {i}",
        )

    monkeypatch.setattr(
        "mltpy.optimizer.auglag_minimize"
        if solver == "auglag"
        else "mltpy._attempt.minimize",
        run,
    )
    result = opt.optimize(
        basis,
        y,
        X,
        config=opt.OptimizerConfig(
            solver=solver, polish=False, max_restarts=2, random_state=0
        ),
    )
    assert result.converged is verified
    assert len(seen) == (2 if verified else 3)
    assert result.n_restarts == len(seen) - 1
    if verified:
        assert_array_equal(result.theta, optimum)
        assert result.raw_success is False
        assert result.solver_message == "raw attempt 1"
        assert result.raw_status == (None if solver == "auglag" else 8)
    else:
        scores = [negative_log_likelihood(t, basis, y, X) for t in points]
        assert result.log_likelihood == pytest.approx(-min(scores))
        assert result.verification["primal_violation"] <= 1e-8


@pytest.mark.parametrize("backend", ["scipy", "auglag", "trust-constr"])
@pytest.mark.parametrize(
    "before,after,after_nll,primal,accept",
    [
        ("verified", "rejected", -1.0, 0.0, False),
        ("rejected", "verified", 1.0, 0.0, True),
        ("verified", "verified", -1.0, 0.0, True),
        ("verified", "verified", 1.0, 0.0, False),
        ("rejected", "rejected", -1.0, 2e-8, False),
        ("rejected", "verified", np.inf, 0.0, False),
    ],
)
def test_polish_competes_under_the_same_ranking(
    backend, before, after, after_nll, primal, accept, monkeypatch
):
    theta, polished = np.array([0.0]), np.array([1.0])

    def score(t):
        return 0.0 if t[0] == 0 else after_nll

    def check(t):
        return evidence(before) if t[0] == 0 else evidence(after, primal)

    if backend == "scipy":
        initial = OptimizeResult(x=theta, nit=2, success=True, status=2, message="xtol")
        monkeypatch.setattr(
            "mltpy._attempt.minimize",
            lambda *a, **kw: OptimizeResult(
                x=polished, nit=1, success=False, status=8, message="polish raw failure"
            ),
        )
        result = opt._scipy_polish(
            initial,
            score,
            score,
            [],
            True,
            check,
            solver="auglag",
            polish=True,
            max_iter=4,
            tol=1e-12,
        )
        actual = result.x
        assert result.nit == 3
        if accept:
            assert result.raw_status == 2 and result.raw_success
            assert "polish raw failure" in result.message
    elif backend == "auglag":
        initial = AugLagResult(
            theta, 0.0, 1, 2, False, 0.0, "raw failure", np.zeros(0), np.zeros(0), 1.0
        )
        result = opt._accept_auglag_polish(
            initial, polished, lambda t, r: replace(r, theta=t), score, check
        )
        actual = result.theta
        assert result.converged is False
        assert "raw failure" in result.message
    else:
        # ADR 0012: trust-constr's active-set polish, same rule and allowance.
        initial = OptimizeResult(x=theta, nit=2, success=False, status=0, message="max")
        monkeypatch.setattr(
            "mltpy._attempt.active_set_polish", lambda *a: _polish_stub(polished)
        )
        result = opt._polish_scipy_attempt(
            initial,
            _dummy_problem(1),
            solver="trust-constr",
            true_nll=score,
            verification_fn=check,
            weight_sum=1.0,
        )
        actual = result.x
        assert result.nit == 2
        if accept:
            assert result.raw_status == 0 and result.raw_success is False
            assert result.message.startswith("trust-constr: max; active-set polish")
        else:
            assert result is initial
    assert_array_equal(actual, polished if accept else theta)


def _dummy_problem(n):
    """A polish problem that is never evaluated (``active_set_polish`` is stubbed)."""
    return PolishProblem(
        fun=lambda t: (0.0, np.zeros(n)),
        hess=lambda t: np.eye(n),
        A=np.zeros((0, n)),
        b=np.zeros(0),
        C=np.zeros((0, n)),
        d=np.zeros(0),
    )


def _trust_constr_raw(theta):
    return OptimizeResult(
        x=np.asarray(theta, dtype=np.float64),
        nit=3,
        success=True,
        status=2,
        message="xtol",
    )


@pytest.mark.parametrize(
    "nll,primal", [(0.0, 2e-8), (np.inf, 0.0), (np.nan, 0.0), ("raises", 0.0)]
)
def test_trust_constr_polish_skips_an_unusable_raw_point(nll, primal, monkeypatch):
    """ADR 0012, Decision 3: only a usable candidate is polished."""

    def never(*args):
        raise AssertionError("an unusable raw point must not be polished")

    def score(t):
        if nll == "raises":
            raise opt.InfeasibleParameterError("h' <= 0")
        return nll

    monkeypatch.setattr("mltpy._attempt.active_set_polish", never)
    raw = _trust_constr_raw([0.0])
    result = opt._polish_scipy_attempt(
        raw,
        _dummy_problem(1),
        solver="trust-constr",
        true_nll=score,
        verification_fn=lambda t: evidence("rejected", primal),
        weight_sum=1.0,
    )
    assert result is raw


@pytest.mark.parametrize(
    "outcome", ["not converged", "InfeasibleParameterError", "LinAlgError", "unchanged"]
)
def test_trust_constr_polish_without_a_candidate_keeps_the_raw_point(
    outcome, monkeypatch
):
    """A non-converged or failed polish proposes nothing; θ, status and message stay."""

    def polish(*args):
        if outcome == "InfeasibleParameterError":
            raise opt.InfeasibleParameterError("trial outside the domain")
        if outcome == "LinAlgError":
            raise np.linalg.LinAlgError("singular")
        if outcome == "unchanged":
            return _polish_stub([0.0])
        return replace(_polish_stub([1.0]), converged=False, reason="iteration limit")

    monkeypatch.setattr("mltpy._attempt.active_set_polish", polish)
    raw = _trust_constr_raw([0.0])
    result = opt._polish_scipy_attempt(
        raw,
        _dummy_problem(1),
        solver="trust-constr",
        true_nll=lambda t: float(t[0] ** 2) - 1.0 if t[0] == 0 else -5.0,
        verification_fn=lambda t: evidence("verified" if t[0] else "rejected"),
        weight_sum=1.0,
    )
    assert result is raw


def test_trust_constr_polish_allowance_is_the_feasibility_price(monkeypatch):
    """Within one class the polished NLL may exceed the raw one by W·(price + 1e-12)."""
    weight_sum, price = 50.0, 1e-6

    def run(excess):
        monkeypatch.setattr(
            "mltpy._attempt.active_set_polish",
            lambda *a: replace(_polish_stub([1.0]), price=price),
        )
        return opt._polish_scipy_attempt(
            _trust_constr_raw([0.0]),
            _dummy_problem(1),
            solver="trust-constr",
            true_nll=lambda t: excess if t[0] else 0.0,
            verification_fn=lambda t: evidence("inconclusive"),
            weight_sum=weight_sum,
        ).x

    allowance = weight_sum * (price + 1e-12)
    assert_array_equal(run(0.99 * allowance), [1.0])
    assert_array_equal(run(1.01 * allowance), [0.0])


def test_trust_constr_polish_restores_eliminated_pins_exactly(monkeypatch):
    """The polish works on full θ; the free vector maps back with exact pins."""
    pinned = 0.3
    polished = np.array([0.5 + 1e-17, pinned + 4e-17, 1.5])

    def to_full(x):
        return np.array([x[0], pinned, x[1]])

    seen = []

    def polish(problem, theta0):
        seen.append(theta0.copy())
        return _polish_stub(polished)

    monkeypatch.setattr("mltpy._attempt.active_set_polish", polish)
    result = opt._polish_scipy_attempt(
        _trust_constr_raw([0.4, 1.4]),
        _dummy_problem(3),
        solver="trust-constr",
        true_nll=lambda t: -float(t[2]),
        verification_fn=lambda t: evidence("inconclusive"),
        weight_sum=1.0,
        to_full=to_full,
        to_free=lambda t: t[[0, 2]],
    )
    assert_array_equal(seen[0], [0.4, pinned, 1.4])
    assert_array_equal(result.x, polished[[0, 2]])
    assert to_full(result.x)[1] == pinned


def _two_point_design(interaction):
    """A convex interior design, its optimum and an auglag stub factory.

    ``h(y) = θ0 + (θ1 − θ0)·y`` on four points: the normal MLE standardises
    ``y``, so the optimum is known in closed form and no row is active.
    """
    y = np.array([0.2, 0.4, 0.6, 0.8])
    basis, X = BernsteinBasis(1, (0.0, 1.0)), None
    optimum = np.array([-y.mean(), 1 - y.mean()]) / y.std()
    if interaction:
        basis = InteractionBasis(basis, OneHotBasis(K=2))
        X = np.repeat([0.0, 1.0], len(y))[:, None]
        y = np.tile(y, 2)
        optimum = np.repeat(optimum, 2)
    return basis, y, X, optimum


def _auglag_stub(points, seen):
    """``auglag_minimize`` returning ``points[i]`` raw, unconverged, per call."""

    def run(*args, **kwargs):
        i = len(seen)
        seen.append(i)
        theta = points[min(i, len(points) - 1)]
        return AugLagResult(
            theta.copy(),
            0.0,
            1,
            1,
            False,
            0.0,
            f"raw attempt {i}",
            np.zeros(0),
            np.zeros(len(theta) // 2),
            1.0,
        )

    return run


def _polish_stub(theta):
    """A converged active-set polish that proposes ``theta``."""
    return PolishResult(
        theta=np.asarray(theta, dtype=np.float64).copy(),
        converged=True,
        reason="stub",
        n_iter=1,
        working=np.zeros(0, dtype=np.intp),
        multipliers_ineq=np.zeros(0),
        multipliers_eq=np.zeros(0),
        n_added=0,
        n_released=0,
        price=0.0,
    )


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("polish", [True, False])
def test_attempt_verified_by_its_polish_ends_failure_retries(
    interaction, polish, monkeypatch
):
    """#228: the stop test judges each auglag attempt's polished candidate.

    Every raw point is 1e-3 off the optimum and fails stationarity. With the
    polish, attempt 1's candidate is verified, so no failure retry runs; the
    raw status and the raw message stay those of that attempt.
    """
    basis, y, X, optimum = _two_point_design(interaction)
    raw = optimum + 1e-3 * np.resize([1.0, -2.0], optimum.size)
    seen = []
    monkeypatch.setattr(opt, "auglag_minimize", _auglag_stub([raw], seen))
    result = opt.optimize(
        basis,
        y,
        X,
        config=opt.OptimizerConfig(polish=polish, max_restarts=2, random_state=0),
    )
    assert result.raw_success is False
    assert result.search.statuses == (("verified",) if polish else ("unverified",))
    if polish:
        assert len(seen) == 1 and result.n_restarts == 0
        assert result.converged
        assert_allclose(result.theta, optimum, rtol=1e-10, atol=1e-12)
        assert result.solver_message.startswith("auglag: raw attempt 0; ")
        assert "active-set polish" in result.solver_message
        assert result.search.objectives[0] == -result.log_likelihood
    else:
        assert len(seen) == 3 and result.n_restarts == 2
        assert not result.converged
        assert_array_equal(result.theta, raw)


@pytest.mark.parametrize("interaction", [False, True])
def test_polish_that_loses_leaves_the_raw_candidate(interaction, monkeypatch):
    """A converged polish with a higher NLL in the same class is not offered."""
    basis, y, X, optimum = _two_point_design(interaction)
    step = 1e-3 * np.resize([1.0, -2.0], optimum.size)
    raw, worse = optimum + step, optimum + 10 * step
    seen = []
    monkeypatch.setattr(opt, "auglag_minimize", _auglag_stub([raw], seen))
    monkeypatch.setattr(opt, "active_set_polish", lambda *a, **k: _polish_stub(worse))
    result = opt.optimize(
        basis, y, X, config=opt.OptimizerConfig(max_restarts=1, random_state=0)
    )
    # The raw candidate stays unverified, so the failure retry still runs.
    assert len(seen) == 2 and result.n_restarts == 1
    assert_array_equal(result.theta, raw)
    assert result.solver_message in ("raw attempt 0", "raw attempt 1")
    nll = negative_log_likelihood(raw, basis, y, X)
    assert result.search.objectives == (pytest.approx(nll, rel=1e-14),)


@pytest.mark.parametrize("interaction", [False, True])
def test_polish_of_an_unusable_raw_point_is_a_candidate(interaction, monkeypatch):
    """A raw point whose NLL is undefined (h' < 0) ranks as unusable.

    Its converged polish is in a better class, so it is the attempt's
    candidate under ADR 0008's ranking; before #228 an unusable raw point was
    never polished.
    """
    basis, y, X, optimum = _two_point_design(interaction)
    decreasing = np.repeat([1.0, 0.0], optimum.size // 2)
    seen = []
    monkeypatch.setattr(opt, "auglag_minimize", _auglag_stub([decreasing], seen))
    monkeypatch.setattr(opt, "active_set_polish", lambda *a, **k: _polish_stub(optimum))
    result = opt.optimize(
        basis, y, X, config=opt.OptimizerConfig(max_restarts=2, random_state=0)
    )
    assert len(seen) == 1 and result.converged
    assert_array_equal(result.theta, optimum)
    assert result.raw_success is False


def test_unusable_raw_point_is_not_polished_into_an_unusable_one(monkeypatch):
    basis, y, X, optimum = _two_point_design(False)
    decreasing = np.array([1.0, 0.0])
    seen = []
    monkeypatch.setattr(opt, "auglag_minimize", _auglag_stub([decreasing], seen))
    monkeypatch.setattr(
        opt, "active_set_polish", lambda *a, **k: _polish_stub([0.5, 0.0])
    )
    with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
        opt.optimize(basis, y, X, config=opt.OptimizerConfig(max_restarts=1))
    assert len(seen) == 2


@pytest.fixture(params=["160_offset_+0.5", "160_offset_-0.5", "weights_global_1e+08"])
def frozen_attempts(request):
    name = request.param
    solver = "auglag" if name.startswith("weights") else "slsqp"
    root = Path(__file__).resolve().parents[1]
    records = json.loads(
        (root / "research/solver-correctness-audit/results.json").read_text()
    )["records"]
    record = next(
        r
        for r in records
        if r["case"] == name
        and r["solver"] == solver
        and r["restarts"] == 3
        and r["start"] == "package default"
    )
    rng = np.random.default_rng(0)
    if solver == "slsqp":
        X, y = rng.uniform(0, 1, (200, 1)), rng.uniform(0.05, 0.95, 200)
        basis = BernsteinBasis(3, (0.0, 1.0))
        kwargs = dict(
            offset=np.full(200, float(name.split("_")[-1])),
            base_distribution="exponential",
        )
    else:
        X = rng.normal(size=(200, 2))
        y = np.exp((X @ np.array([0.8, -0.5]) + rng.logistic(size=200)) / 3.0)
        basis = BernsteinBasis(6, (0.0, float(y.max()) * 1.05))
        kwargs = dict(weights=np.full(200, 1e8))
    return record, basis, y, X, kwargs


def test_recorded_audit_verdicts_keep_the_accepted_attempt(frozen_attempts):
    record, basis, y, X, kwargs = frozen_attempts
    attempts = iter(record["attempts"])
    best, _, _ = opt._restart_loop(
        np.zeros(len(record["theta"])),
        opt.OptimizerConfig(max_restarts=len(record["attempts"]) - 1),
        lambda t: t,
        lambda t: next(attempts),
        lambda r: r["success"],
        lambda r: negative_log_likelihood(np.array(r["theta"]), basis, y, X, **kwargs),
        verification_fn=lambda r: evidence(
            "verified" if r["verdict"] == "accepted" else r["verdict"], r["primal_viol"]
        ),
    )
    expected = {"160_offset_+0.5": 2, "160_offset_-0.5": 0, "weights_global_1e+08": 1}
    assert best is record["attempts"][expected[record["case"]]]


def test_frozen_audit_points_obey_current_gate(frozen_attempts, monkeypatch):
    record, basis, y, X, kwargs = frozen_attempts
    attempts = iter(record["attempts"])
    solver = record["solver"]

    def run(*args, **kw):
        r = next(attempts)
        theta = np.array(r["theta"])
        if solver == "auglag":
            return AugLagResult(
                theta,
                0.0,
                1,
                1,
                r["success"],
                0.0,
                r["message"],
                np.zeros(0),
                np.zeros(basis.order),
                1.0,
            )
        return OptimizeResult(
            x=theta,
            fun=0.0,
            nit=1,
            success=r["success"],
            status=8,
            message=r["message"],
        )

    monkeypatch.setattr(
        "mltpy.optimizer.auglag_minimize"
        if solver == "auglag"
        else "mltpy._attempt.minimize",
        run,
    )
    result = opt.optimize(
        basis,
        y,
        X,
        config=opt.OptimizerConfig(
            solver=solver, max_restarts=len(record["attempts"]) - 1, polish=False
        ),
        **kwargs,
    )
    # The exponential points have dependent active support rows. Before ADR 0015
    # the gate called every attempt inconclusive on rank and kept the cheapest
    # (attempts 0 and 2); under MFCQ it verifies the attempt the historical
    # audit accepted, which ends the failure retries. The weighted case's
    # point is still unverified.
    expected = {"160_offset_+0.5": 2, "160_offset_-0.5": 0, "weights_global_1e+08": 1}
    assert_array_equal(
        result.theta, record["attempts"][expected[record["case"]]]["theta"]
    )
    exponential = record["case"].startswith("160_offset")
    assert result.converged == exponential
    if exponential:
        assert result.verification["constraint_qualification"] == "MFCQ"
        assert result.n_restarts == expected[record["case"]]
    assert result.verification["primal_violation"] <= 1e-8


@pytest.mark.parametrize("polish", [True, False])
def test_trust_constr_attempt_verified_by_its_polish_ends_failure_retries(
    polish, monkeypatch
):
    """ADR 0012, Decision 3: the stop test judges the polished candidate.

    A support-row design (exponential, one covariate): every raw trust-constr
    point has a failed raw status. The polish runs whatever that status, and
    the gate verifies its point, so no failure retry and no SLSQP refinement
    runs. Exponential shift MLEs put every support row on the floor; the real
    gate verifies the polished point under MFCQ (ADR 0015).
    """
    rng = np.random.default_rng(5)
    y = rng.uniform(0.05, 0.95, 40)
    X = rng.uniform(-0.5, 0.5, (40, 1))
    basis = BernsteinBasis(2, (0.0, 1.0))
    kwargs = dict(offset=np.full(40, 0.5), base_distribution="exponential")
    reference = opt.optimize(
        basis, y, X, config=opt.OptimizerConfig(random_state=0), **kwargs
    )
    assert reference.verification["constraint_qualification"] == "MFCQ"
    target = reference.theta
    raw = target + 1e-3 * np.array([0.0, 1.0, 2.0, 0.0])
    methods, polished = [], []

    def run(fun, x0, **kw):
        methods.append(kw["method"])
        if kw["method"] == "slsqp":
            raise AssertionError("no SLSQP refinement after an accepted polish")
        return OptimizeResult(
            x=raw.copy(), fun=0.0, nit=5, success=False, status=0, message="raw"
        )

    def polish_stub(problem, theta0):
        polished.append(theta0.copy())
        return _polish_stub(target)

    monkeypatch.setattr("mltpy._attempt.minimize", run)
    monkeypatch.setattr("mltpy._attempt.active_set_polish", polish_stub)
    result = opt.optimize(
        basis,
        y,
        X,
        config=opt.OptimizerConfig(
            solver="trust-constr", polish=polish, max_restarts=2, random_state=0
        ),
        **kwargs,
    )
    assert result.raw_success is False and result.raw_status == 0
    if polish:
        assert methods == ["trust-constr"] and result.n_restarts == 0
        assert len(polished) == 1
        assert_array_equal(polished[0], raw)
        assert result.converged
        assert_array_equal(result.theta, target)
        assert result.solver_message.startswith("trust-constr: raw; active-set")
        assert result.search.statuses == ("verified",)
        assert result.search.objectives[0] == -result.log_likelihood
    else:
        assert methods == ["trust-constr"] * 3 and result.n_restarts == 2
        assert not polished and not result.converged
        assert_array_equal(result.theta, raw)
