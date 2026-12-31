"""Restart and polish selection uses verified convergence, feasibility, then NLL."""

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from _scripted_attempts import (
    Outcome,
    auglag_context,
    auglag_raw,
    dummy_problem,
    evidence,
    polish_stub,
    scipy_context,
    scripted_restart_loop,
)
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import OptimizeResult

import mltpy.optimizer as opt
from mltpy._attempt import (
    REAL_SOLVERS,
    UNUSABLE,
    CandidateRank,
    CertificateClass,
    _candidate_rank,
    finish_attempt,
    using_solvers,
)
from mltpy._auglag import AugLagResult
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.likelihood import negative_log_likelihood


@pytest.mark.parametrize("raw_success", [False, True])
@pytest.mark.parametrize("bad", ["unverified", "infeasible", "nonfinite", "sentinel"])
def test_verified_beats_cheaper_attempt_and_raw_status_does_not_stop(bad, raw_success):
    cheap = Outcome(
        np.inf if bad in ("nonfinite", "sentinel") else -10.0,
        evidence("rejected", 2e-8 if bad == "infeasible" else 0.0),
    )
    good = Outcome(10.0, evidence("verified"), raw_success=raw_success)
    (best, value, retries), _ = scripted_restart_loop(
        [cheap, good], opt.OptimizerConfig(max_restarts=4)
    )
    assert best is good and value == 10.0 and retries == 1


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
    assert min(candidates, key=lambda c: _candidate_rank(*c)) is candidates[0]
    assert min(candidates[2:], key=lambda c: _candidate_rank(*c)) is candidates[3]


@pytest.mark.parametrize(
    ("nll", "gate_evidence", "certificate_class", "ranked_nll"),
    [
        (3.0, evidence("verified"), CertificateClass.VERIFIED, 3.0),
        (3.0, evidence("inconclusive"), CertificateClass.UNVERIFIED, 3.0),
        (3.0, evidence("rejected"), CertificateClass.UNVERIFIED, 3.0),
        (3.0, evidence("verified", 2e-8), CertificateClass.UNUSABLE, np.inf),
        (np.nan, evidence("verified"), CertificateClass.UNUSABLE, np.inf),
        (3.0, {"verdict": "rejected"}, CertificateClass.UNUSABLE, np.inf),
    ],
)
def test_rank_names_its_class_and_nll(
    nll, gate_evidence, certificate_class, ranked_nll
):
    rank = _candidate_rank(nll, gate_evidence)
    assert rank.certificate_class is certificate_class
    assert rank.nll == ranked_nll
    assert rank.verified is (certificate_class is CertificateClass.VERIFIED)
    assert rank.usable is (certificate_class is not CertificateClass.UNUSABLE)


def test_ranks_order_by_class_then_nll_and_ties_do_not_win():
    ranks = [
        CandidateRank(CertificateClass.VERIFIED, 1.0),
        CandidateRank(CertificateClass.VERIFIED, 2.0),
        CandidateRank(CertificateClass.UNVERIFIED, -5.0),
        CandidateRank(CertificateClass.UNVERIFIED, 0.0),
        UNUSABLE,
    ]
    assert sorted(reversed(ranks)) == ranks
    assert all(a < b for a, b in itertools.pairwise(ranks))
    # The restart loop replaces its best only by a strictly better rank.
    assert not ranks[0] < replace(ranks[0])
    assert not UNUSABLE < replace(UNUSABLE)


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("verified", [False, True])
def test_all_routes_stop_only_on_verification(
    solver, interaction, verified, script_solvers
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

    script_solvers(**{"auglag" if solver == "auglag" else "minimize": run})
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

    monkeypatch.setattr(
        "mltpy._attempt.active_set_polish", lambda *a: polish_stub(polished)
    )
    shared = dict(true_nll=score, gate=check)
    if backend == "scipy":
        raw = OptimizeResult(x=theta, nit=2, success=True, status=2, message="xtol")

        def refine(*args, **kwargs):
            return OptimizeResult(
                x=polished, nit=1, success=False, status=8, message="polish raw failure"
            )

        ctx = scipy_context(
            solver="slsqp",
            max_iter=4,
            solvers=replace(REAL_SOLVERS, minimize=refine),
            **shared,
        )
        head, n_iter = "slsqp: xtol; SLSQP polish: polish raw failure", 3
    elif backend == "auglag":
        raw = auglag_raw(theta, message="raw failure")
        ctx = auglag_context(polish_problem=dummy_problem(1), **shared)
        head, n_iter = "auglag: raw failure; active-set polish", 2
    else:
        # ADR 0012: trust-constr's active-set polish, same rule and allowance.
        raw = OptimizeResult(x=theta, nit=2, success=False, status=0, message="max")
        ctx = scipy_context(polish_problem=dummy_problem(1), **shared)
        head, n_iter = "trust-constr: max; active-set polish", 2
    result = finish_attempt(raw, theta, ctx)
    assert_array_equal(result.theta, polished if accept else theta)
    assert result.n_iter == n_iter
    # The raw status is the solver's own, whichever point is offered.
    assert result.raw_success is (backend == "scipy")
    assert result.raw_status == {"scipy": 2, "auglag": None}.get(backend, 0)
    assert len(result.stages) == accept
    assert result.message.startswith(head if accept else result.raw_message)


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


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("polish", [True, False])
def test_attempt_verified_by_its_polish_ends_failure_retries(
    interaction, polish, script_solvers
):
    """#228: the stop test judges each auglag attempt's polished candidate.

    Every raw point is 1e-3 off the optimum and fails stationarity. With the
    polish, attempt 1's candidate is verified, so no failure retry runs; the
    raw status and the raw message stay those of that attempt.
    """
    basis, y, X, optimum = _two_point_design(interaction)
    raw = optimum + 1e-3 * np.resize([1.0, -2.0], optimum.size)
    seen = []
    script_solvers(auglag=_auglag_stub([raw], seen))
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
def test_polish_that_loses_leaves_the_raw_candidate(
    interaction, monkeypatch, script_solvers
):
    """A converged polish with a higher NLL in the same class is not offered."""
    basis, y, X, optimum = _two_point_design(interaction)
    step = 1e-3 * np.resize([1.0, -2.0], optimum.size)
    raw, worse = optimum + step, optimum + 10 * step
    seen = []
    script_solvers(auglag=_auglag_stub([raw], seen))
    monkeypatch.setattr(
        "mltpy._attempt.active_set_polish", lambda *a, **k: polish_stub(worse)
    )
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
def test_polish_of_an_unusable_raw_point_is_a_candidate(
    interaction, monkeypatch, script_solvers
):
    """A raw point whose NLL is undefined (h' < 0) ranks as unusable.

    Its converged polish is in a better class, so it is the attempt's
    candidate under ADR 0008's ranking; before #228 an unusable raw point was
    never polished.
    """
    basis, y, X, optimum = _two_point_design(interaction)
    decreasing = np.repeat([1.0, 0.0], optimum.size // 2)
    seen = []
    script_solvers(auglag=_auglag_stub([decreasing], seen))
    monkeypatch.setattr(
        "mltpy._attempt.active_set_polish", lambda *a, **k: polish_stub(optimum)
    )
    result = opt.optimize(
        basis, y, X, config=opt.OptimizerConfig(max_restarts=2, random_state=0)
    )
    assert len(seen) == 1 and result.converged
    assert_array_equal(result.theta, optimum)
    assert result.raw_success is False


def test_unusable_raw_point_is_not_polished_into_an_unusable_one(
    monkeypatch, script_solvers
):
    basis, y, X, optimum = _two_point_design(False)
    decreasing = np.array([1.0, 0.0])
    seen = []
    script_solvers(auglag=_auglag_stub([decreasing], seen))
    monkeypatch.setattr(
        "mltpy._attempt.active_set_polish",
        lambda *a, **k: polish_stub([0.5, 0.0]),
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
    outcomes = [
        Outcome(
            negative_log_likelihood(np.array(r["theta"]), basis, y, X, **kwargs),
            evidence(
                "verified" if r["verdict"] == "accepted" else r["verdict"],
                r["primal_viol"],
            ),
            raw_success=r["success"],
        )
        for r in record["attempts"]
    ]
    (best, _, _), _ = scripted_restart_loop(
        outcomes, opt.OptimizerConfig(max_restarts=len(outcomes) - 1)
    )
    expected = {"160_offset_+0.5": 2, "160_offset_-0.5": 0, "weights_global_1e+08": 1}
    assert best is outcomes[expected[record["case"]]]


def test_frozen_audit_points_obey_current_gate(frozen_attempts, script_solvers):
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

    script_solvers(**{"auglag" if solver == "auglag" else "minimize": run})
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

    def polish_to_target(problem, theta0):
        polished.append(theta0.copy())
        return polish_stub(target)

    monkeypatch.setattr("mltpy._attempt.active_set_polish", polish_to_target)
    with using_solvers(replace(REAL_SOLVERS, minimize=run)):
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
