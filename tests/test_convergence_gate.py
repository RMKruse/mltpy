"""Production verification agrees with the independent calibrated test checker."""

import contextlib
import hashlib
import json
import warnings
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import _solver_checker as S
import numpy as np
import pytest
from _fit_rows import shift_rows
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult, brentq
from test_optimizer_weight_scale import PATHS, SOLVERS, problem
from test_solver_checker import quadratic

import mltpy._convergence as gate
import mltpy.optimizer as opt
from mltpy._attempt import (
    CandidateRank,
    CertificateClass,
    Solvers,
    _candidate_rank,
    using_solvers,
)
from mltpy._auglag import AugLagResult
from mltpy._kink import laplace_kink_rows
from mltpy._polish import PolishResult
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.constraints import ConstraintMatrices
from mltpy.likelihood import negative_log_likelihood
from mltpy.model import ConditionalTransformationModel, ConvergenceWarning
from mltpy.variables import CensoredData, CensoringType


def production(prob, theta):
    value, grad = prob.f_lib(theta)
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d, prob.nl)
    return gate.verify(theta, value, grad / prob.W, cm, prob.anchor)


def _point(theta, basis, y, X, weights, offset, scaling, pins):
    """The gate's kink candidates at ``theta`` (``None`` without an exact row)."""
    n = y.n if isinstance(y, CensoredData) else len(y)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    rows = laplace_kink_rows(basis, y, X, w / w.sum(), offset, scaling, pins)
    return None if rows is None else gate.kink_point(rows, theta)


def _signs_resolved(*args):
    """Whether every movable exact row's h is off 0 beyond its rounding error."""
    point = _point(*args)
    return point is None or not point.unresolved.any()


def _has_kink_row(*args):
    """Whether some movable exact row has ``|h| <= 1e-6``."""
    point = _point(*args)
    return point is not None and point.has_kink_row


@pytest.mark.parametrize("weight", [1e-8, 1.0, 1e8])
@pytest.mark.parametrize("constant", [-1e8, 0.0, 1e8])
@pytest.mark.parametrize(
    "point", [[1.0, 2.0], [1.0, 0.0], [1 + 5e-8, 2.0], [1 - 2e-8, 2.0]]
)
def test_calibrated_quadratic(weight, constant, point):
    prob, theta = quadratic(weight, constant), np.array(point)
    actual, expected = production(prob, theta), S.check(prob, theta)
    assert actual["verdict"] == {"accepted": "verified"}.get(
        expected["verdict"], expected["verdict"]
    )
    if "per_threshold" in actual:
        for tau, row in actual["per_threshold"].items():
            for a, b in [
                ("stationarity", "stationarity"),
                ("dual_violation", "dual_viol"),
                ("complementarity", "complementarity_sum"),
            ]:
                assert row[a] == pytest.approx(
                    expected["per_threshold"][tau][b], abs=1e-14
                )


@pytest.mark.parametrize("perturb", [0.0, 1e-13])
def test_dependent_or_sensitive_rank_stays_inconclusive(perturb):
    # (1, 0) is not stationary: ∇F = (1, -2) has no nonnegative combination of
    # the duplicate rows, so the residual gates fail and MFCQ cannot verify.
    prob = replace(quadratic(), A=np.array([[1.0, 0.0], [1.0, perturb]]), b=np.ones(2))
    out = production(prob, np.array([1.0, 0.0]))
    assert out["verdict"] == "inconclusive"
    assert "first-order gates fail at tau = 1e-08, 1e-07, 1e-06" in out["reason"]
    assert out["constraint_qualification"] == "MFCQ"


# ---------------------------------------------------------------------------
# ADR 0015: MFCQ in the library gate
# ---------------------------------------------------------------------------


def _mfcq_problem(A, b, C=None, d=None, n=2):
    """The calibrated quadratic min ½‖θ − (0, 2, …)‖² under the given rows."""
    target = np.r_[0.0, 2.0, np.zeros(n - 2)]

    def objective(t):
        delta = t - target
        return 0.5 * float(delta @ delta), delta

    # Written separately so a broken library callback cannot change the oracle.
    def oracle(t):
        return 0.5 * float(np.sum((t - target) ** 2)), t - target

    return replace(
        quadratic(),
        f_lib=objective,
        f_ind=oracle,
        anchor=np.zeros(n),
        definition=S.Quadratic(np.eye(n)),
        A=np.asarray(A, float),
        b=np.asarray(b, float),
        C=np.zeros((0, n)) if C is None else np.asarray(C, float),
        d=np.zeros(0) if d is None else np.asarray(d, float),
    )


@pytest.mark.parametrize(
    "rows,point,t_star",
    [
        # Duplicate rows at the minimiser (1, 2); each normalised row is (1, 0).
        ([[1.0, 0.0], [1.0, 0.0]], [1.0, 2.0], 1.0),
        # A rank-sensitive pair; both rows still point the same way.
        ([[1.0, 0.0], [1.0, 1e-13]], [1.0, 2.0], 1.0),
        # Three rows through one vertex in the plane, normalised to (1, 0),
        # (⅓, ⅓) and (½, −½): d = (1, ⅕) balances the last two at t* = 0.4.
        ([[1.0, 0.0], [1.0, 1.0], [1.0, -1.0]], [1.0, 2.0], 0.4),
    ],
)
def test_dependent_rows_at_a_kkt_point_are_verified_under_mfcq(rows, point, t_star):
    rows = np.array(rows)
    point = np.array(point)
    prob = _mfcq_problem(rows, rows @ point)
    out = production(prob, point)
    assert out["verdict"] == "verified", out["reason"]
    assert out["constraint_qualification"] == "MFCQ"
    assert out["reason"].endswith("under MFCQ (rank-deficient active Jacobian)")
    assert set(out["t_star"]) == {"1e-08", "1e-07", "1e-06"}
    for tau, row in out["per_threshold"].items():
        assert row["lp_status"] == 0
        assert row["t_star"] == out["t_star"][tau] >= 1e-3
        assert min(row["ranks"]) < row["active"].size  # deficient or sensitive
        assert row["pass"]
    if t_star is not None:
        assert_allclose(list(out["t_star"].values()), t_star, rtol=1e-9)
    # The test checker's MFCQ certificate agrees, and its t* is the library's.
    cert = S.certify_mfcq(prob, point)
    assert cert["verdict"] == "certified", cert
    assert_allclose(
        [cert["t_star"][tau] for tau in out["t_star"]],
        list(out["t_star"].values()),
        rtol=1e-9,
    )


def test_mfcq_runs_in_the_null_space_of_equality_and_pin_rows():
    # θ₂ is pinned; duplicate rows on θ₀ are active; the LP's d keeps θ₂ fixed.
    rows = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    point = np.array([1.0, 2.0, 0.0])
    prob = _mfcq_problem(rows, rows @ point, C=[[0.0, 0.0, 1.0]], d=[0.0], n=3)
    out = production(prob, point)
    assert out["verdict"] == "verified", out["reason"]
    assert out["constraint_qualification"] == "MFCQ"
    assert out["equality_ranks"] == [1, 1, 1]
    cert = S.certify_mfcq(prob, point)
    assert cert["verdict"] == "certified"
    assert_allclose(
        list(out["t_star"].values()), list(cert["t_star"].values()), rtol=1e-9
    )


@pytest.mark.parametrize(
    "A,C,point,reason",
    [
        # Two opposing rows pin θ₀ = 1 from both sides: t* = 0. This is the
        # shape of the squeezed coefficient (#245), now a fixed coefficient.
        (
            [[1.0, 0.0], [-1.0, 0.0]],
            None,
            [1.0, 2.0],
            "MFCQ margin t* < 0.001 at tau = 1e-08, 1e-07, 1e-06",
        ),
        # Dependent equality rows; the inequality rows alone would qualify.
        (
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0]],
            [1.0, 2.0],
            "equality and pin rows are linearly dependent",
        ),
        # Duplicate rows at a non-stationary point: the residuals fail.
        (
            [[1.0, 0.0], [1.0, 0.0]],
            None,
            [1.0, 0.0],
            "first-order gates fail at tau = 1e-08, 1e-07, 1e-06",
        ),
    ],
)
def test_rank_deficient_points_without_mfcq_stay_inconclusive(A, C, point, reason):
    A, point = np.array(A), np.array(point)
    C = None if C is None else np.array(C)
    prob = _mfcq_problem(A, A @ point, C, None if C is None else C @ point)
    out = production(prob, point)
    assert out["verdict"] == "inconclusive"
    assert out["reason"].startswith(
        "rank-deficient active Jacobian; not verified under MFCQ: "
    )
    assert reason in out["reason"]
    # The test checker does not certify these either.
    assert S.certify_mfcq(prob, point)["verdict"] == "not certified"


def test_full_rank_point_with_a_small_margin_stays_licq():
    # A singleton row 1e-6·θ ≥ -1e-12, active at θ = -1e-6, with multiplier 1e6:
    # t* = 1e-6 is below the MFCQ floor, but the rank is full, so LICQ decides.
    cm = ConstraintMatrices(
        np.array([[1e-6]]), np.array([-1e-12]), np.zeros((0, 1)), np.zeros(0)
    )
    out = gate.verify(np.array([-1e-6]), 0.0, np.ones(1), cm, np.zeros(1))
    assert out["verdict"] == "verified"
    assert out["constraint_qualification"] == "LICQ"
    assert out["reason"] == "all first-order gates pass"
    assert "t_star" not in out
    assert_allclose(out["per_threshold"]["1e-06"]["mu_ineq"], [1e6], rtol=1e-9)


def test_mfcq_is_read_at_every_threshold_once_licq_fails_at_one():
    """Two parallel rows, the second active only from 1e-7 on.

    LICQ holds at 1e-8 and fails above it. The smooth gate then needs MFCQ at
    all three thresholds, 1e-8 included (ADR 0015, Decision 3). The kink
    certificate reads it per threshold (ADR 0017, Decision 4):
    ``test_kink_gate.test_constraint_qualification_is_per_threshold``.
    """
    rows = np.array([[1.0, 0.0], [1.0, 0.0]])
    prob = _mfcq_problem(rows, np.array([1.0, 1.0 - 5e-8]))
    out = production(prob, np.array([1.0, 2.0]))
    assert out["verdict"] == "verified"
    assert out["constraint_qualification"] == "MFCQ"
    per = out["per_threshold"]
    assert [row["active"].size for row in per.values()] == [1, 2, 2]
    assert_allclose([row["t_star"] for row in per.values()], 1.0, rtol=1e-9)
    assert list(out["t_star"]) == list(per)


@pytest.mark.parametrize("slack,tau", [(0.0, 1e-8), (5e-8, 1e-7), (5e-7, 1e-6)])
def test_mfcq_false_keeps_the_rank_veto_record(slack, tau):
    """The record names the first threshold where the rank falls short."""
    rows = np.array([[1.0, 0.0], [1.0, 0.0]])
    prob = _mfcq_problem(rows, np.array([1.0, 1.0 - slack]))
    value, grad = prob.f_lib(np.array([1.0, 2.0]))
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d)
    out = gate.verify(np.array([1.0, 2.0]), value, grad, cm, prob.anchor, mfcq=False)
    assert out["verdict"] == "inconclusive"
    assert out["reason"] == "rank-deficient or rank-sensitive active Jacobian"
    assert out["activity_threshold"] == tau
    assert out["ranks"] == [1, 1, 1]
    assert "constraint_qualification" not in out and "per_threshold" not in out


@pytest.mark.parametrize("status,x", [(2, None), (0, [np.nan, 0.0, 1.0])])
def test_failed_mfcq_lp_is_inconclusive(monkeypatch, status, x):
    monkeypatch.setattr(
        gate,
        "linprog",
        lambda *a, **k: OptimizeResult(
            status=status, x=None if x is None else np.array(x)
        ),
    )
    rows = np.array([[1.0, 0.0], [1.0, 0.0]])
    out = production(_mfcq_problem(rows, np.ones(2)), np.array([1.0, 2.0]))
    assert out["verdict"] == "inconclusive"
    assert "MFCQ LP failed at tau = 1e-08, 1e-07, 1e-06" in out["reason"]
    assert out["constraint_qualification"] is None
    assert all(row["lp_status"] == status for row in out["per_threshold"].values())


@pytest.mark.parametrize("slack,expected_lps", [(0.0, 1), (5e-8, 2)])
def test_one_mfcq_lp_per_distinct_active_set(monkeypatch, slack, expected_lps):
    # The third row's normalised slack is active at 1e-7 and 1e-6 only when
    # slack = 5e-8: two distinct active sets, so two LPs.
    calls = []
    real = gate.linprog

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(gate, "linprog", counting)
    rows = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    point = np.array([1.0, 2.0])
    b = rows @ point - [0.0, 0.0, 2 * slack]  # the third row's scale is 2
    out = production(_mfcq_problem(rows, b), point)
    assert out["verdict"] == "verified"
    assert len(calls) == expected_lps


def test_empty_active_set_with_dependent_equalities_is_inconclusive():
    # No inequality rows: the rank deficiency is in C alone, t* = inf.
    C = np.array([[1.0, 0.0], [2.0, 0.0]])
    prob = _mfcq_problem(np.zeros((0, 2)), np.zeros(0), C, C @ [0.0, 2.0])
    out = production(prob, np.array([0.0, 2.0]))
    assert out["verdict"] == "inconclusive"
    assert out["reason"].endswith("equality and pin rows are linearly dependent")
    assert all(t == np.inf for t in out["t_star"].values())


def test_verify_point_keeps_the_class_exclusion():
    rows = np.array([[1.0, 0.0], [1.0, 0.0]])
    prob = _mfcq_problem(rows, np.ones(2))
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d)
    point = np.array([1.0, 2.0])
    assert (
        opt._verify_point(point, prob.f_lib, cm, prob.anchor, 1.0)["verdict"]
        == "verified"
    )
    out = opt._verify_point(point, prob.f_lib, cm, prob.anchor, 1.0, smooth_class=False)
    assert out["reason"] == "rank-deficient or rank-sensitive active Jacobian"


def test_rank_deficient_exponential_polr_fit_stays_inconclusive(monkeypatch):
    # Level 0 is empty, so θ₀ sits on its support floor and the duplicate
    # support rows of level-1 observations are all active. Exponential
    # ordinal cutpoints are outside ADR 0015's class: the rank veto stays.
    from mltpy import Polr

    seen = []
    real = opt.verify

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(opt, "verify", spy)
    rng = np.random.default_rng(0)
    y = rng.integers(1, 4, 60)
    X = rng.normal(size=(60, 1))
    with pytest.warns(ConvergenceWarning):
        Polr(distribution="exponential", levels=[0, 1, 2, 3]).fit(y, X=X)
    args, kwargs = seen[-1]
    assert kwargs == {"mfcq": False}
    last = real(*args, **kwargs)
    assert last["reason"] == "rank-deficient or rank-sensitive active Jacobian"
    # The class, not the margin, is what keeps it inconclusive.
    assert real(*args, mfcq=True)["constraint_qualification"] == "MFCQ"


@pytest.mark.parametrize("equality", [False, True])
@pytest.mark.parametrize(
    "violation,verdict", [(0.999e-8, "verified"), (1.001e-8, "rejected")]
)
def test_feasibility_boundary(equality, violation, verdict):
    empty = np.zeros((0, 1))
    cm = ConstraintMatrices(
        empty if equality else np.ones((1, 1)),
        np.zeros(0 if equality else 1),
        np.ones((1, 1)) if equality else empty,
        np.zeros(1 if equality else 0),
    )
    result = gate.verify(np.array([-violation]), 0.0, np.zeros(1), cm, np.zeros(1))
    assert result["verdict"] == verdict


@pytest.mark.parametrize("value,gradient", [(np.inf, [0.0]), (0.0, [np.nan])])
def test_nonfinite_evaluation_cannot_verify(value, gradient):
    cm = ConstraintMatrices(
        np.zeros((0, 1)), np.zeros(0), np.zeros((0, 1)), np.zeros(0)
    )
    checked = gate.verify(np.zeros(1), value, np.array(gradient), cm, np.zeros(1))
    assert checked["verdict"] != "verified"
    if np.isfinite(value):
        # A bad gradient cannot verify, but must not erase known feasibility.
        assert checked["primal_violation"] == 0.0
        assert _candidate_rank(value, checked) == CandidateRank(
            CertificateClass.UNVERIFIED, value
        )


@pytest.mark.parametrize(
    "point,weights,pins,smooth",
    [
        ([0.0, 1.0], None, {}, False),
        ([1e-5, 1.0], None, {}, True),
        ([-1e-5, 1.0], None, {}, True),
        ([0.0, 1.0], np.array([0.0, 1.0]), {}, True),
        ([0.0, 1.0], None, {0: 0.0}, True),
    ],
)
def test_laplace_exact_rows_are_point_and_direction_specific(
    point, weights, pins, smooth
):
    assert (
        _signs_resolved(
            np.array(point),
            BernsteinBasis(1, (0.0, 1.0)),
            np.array([0.0, 1.0]),
            None,
            weights,
            None,
            None,
            pins,
        )
        == smooth
    )


def test_censored_laplace_zero_endpoint_is_first_order_smooth():
    y = CensoredData.right_censored(np.array([0.0]), np.array([True]))
    assert _signs_resolved(
        np.array([0.0, 1.0]),
        BernsteinBasis(1, (0.0, 1.0)),
        y,
        None,
        None,
        None,
        None,
        {},
    )


def test_laplace_roundoff_cancellation_is_inconclusive():
    basis = BernsteinBasis(1, (0.0, 1.0))
    for shift, smooth in [(1e-17, False), (1e-4, True)]:
        assert (
            _signs_resolved(
                np.array([-1.0, 1.0]),
                basis,
                np.array([0.5]),
                None,
                None,
                np.array([shift]),
                None,
                {},
            )
            == smooth
        )


@pytest.mark.parametrize("interaction", [False, True])
def test_laplace_scaling_and_fixed_transformations(interaction):
    basis = BernsteinBasis(1, (0.0, 1.0))
    theta, X, pins = np.array([0.0, 1.0, 0.0, 0.2]), np.ones((1, 1)), {0: 0.0, 2: 0.0}
    if interaction:
        basis = InteractionBasis(basis, BernsteinBasis(1, (0.0, 1.0)))
        theta, X, pins = (
            np.array([-1.0, 1.0, 2.0, 3.0, 0.2]),
            np.array([[0.5]]),
            {0: -1.0, 1: 1.0},
        )
    args = (theta, basis, np.array([0.0]), X, None, None, np.ones((1, 1)))
    assert not _signs_resolved(*args, {})
    assert _signs_resolved(*args, pins)


def test_undefined_original_likelihood_cannot_be_a_penalty_certificate():
    from mltpy.likelihood import InfeasibleParameterError

    result = opt.OptimizationResult(
        np.array([1.0, 2.0]), -1e10, True, 1, 0, "raw success", raw_success=True
    )
    prob = quadratic()

    def undefined(t):
        raise InfeasibleParameterError("zero-probability positive-weight row")

    evidence = opt._verify_point(
        result.theta,
        undefined,
        ConstraintMatrices(prob.A, prob.b, prob.C, prob.d),
        prob.anchor,
        1.0,
    )
    assert evidence["verdict"] == "rejected"


def test_polish_cannot_replace_verified_point(monkeypatch, script_solvers):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    optimum = np.array([-y.mean(), 1.0 - y.mean()]) / y.std()
    script_solvers(
        auglag=lambda *a, **kw: AugLagResult(
            optimum.copy(),
            0.0,
            1,
            1,
            True,
            0.0,
            "raw convergence",
            np.zeros(0),
            np.zeros(1),
            1.0,
        ),
    )
    monkeypatch.setattr(
        "mltpy._attempt.active_set_polish",
        lambda *a, **kw: PolishResult(
            theta=np.array([0.0, 1.0]),
            converged=True,
            reason="stub",
            n_iter=1,
            working=np.zeros(0, dtype=np.intp),
            multipliers_ineq=np.zeros(0),
            multipliers_eq=np.zeros(0),
            n_added=0,
            n_released=0,
            price=0.0,
        ),
    )
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)), y, config=opt.OptimizerConfig(max_restarts=0)
    )
    assert result.raw_success and result.converged
    assert_allclose(result.theta, optimum, atol=0, rtol=0)


def test_scipy_polish_keeps_original_backend_status(script_solvers):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    optimum = np.array([-y.mean(), 1.0 - y.mean()]) / y.std()

    def run(fun, x, **kwargs):
        polished = kwargs["method"] == "slsqp"
        return OptimizeResult(
            x=optimum.copy() if polished else x.copy(),
            fun=0.0,
            success=True,
            status=0 if polished else 2,
            nit=1,
            message="polished" if polished else "xtol termination",
        )

    script_solvers(minimize=run)
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)),
        y,
        config=opt.OptimizerConfig(solver="trust-constr", max_restarts=0),
    )
    assert result.converged and result.raw_success
    assert result.raw_status == 2
    assert "xtol termination" in result.solver_message
    assert "polished" in result.solver_message


def test_failed_multiplier_refit_is_inconclusive(monkeypatch):
    monkeypatch.setattr(
        gate, "lsq_linear", lambda *a, **kw: OptimizeResult(success=False)
    )
    assert production(quadratic(), np.array([1.0, 2.0]))["verdict"] == "inconclusive"


def test_nonlinear_scale_is_fixed_at_common_anchor():
    empty = np.zeros((0, 1))
    prob = S.Problem(
        1.0,
        lambda t: (float(t[0]), np.ones(1)),
        lambda t: (float(t[0]), np.ones(1)),
        empty,
        np.zeros(0),
        empty,
        np.zeros(0),
        np.array([2.0]),
        nl=lambda t: (t**2 - 1.0, (2 * t).reshape(1, 1)),
    )
    result = production(prob, np.ones(1))
    assert result["verdict"] == "verified"
    for row in result["per_threshold"].values():
        assert_allclose(row["mu_ineq"], [2.0])


def test_complementarity_is_sum_and_negative_multipliers_fail(monkeypatch):
    prob = S.Problem(
        1.0,
        lambda t: (float(t.sum()), np.ones(2)),
        lambda t: (float(t.sum()), np.ones(2)),
        np.eye(2),
        np.zeros(2),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(2),
    )
    result = production(prob, np.full(2, 0.75e-6))
    assert result["verdict"] != "verified"
    assert result["per_threshold"]["1e-06"]["complementarity"] == pytest.approx(1.5e-6)
    monkeypatch.setattr(
        gate,
        "lsq_linear",
        lambda *a, **kw: OptimizeResult(success=True, x=np.array([-1.0])),
    )
    result = production(quadratic(), np.array([1.0, 2.0]))
    assert result["verdict"] == "rejected"
    assert result["per_threshold"]["1e-08"]["dual_violation"] == 1.0


@pytest.mark.parametrize(
    "kind", ["bound", "monotonicity", "linear_support", "scaled_support"]
)
@pytest.mark.parametrize(
    "violation,verdict", [(0.999e-8, "verified"), (1.001e-8, "rejected")]
)
def test_each_canonical_row_at_feasibility_boundary(kind, violation, verdict):
    cm = shift_rows(
        2,
        total_params=3,
        nonneg_lower="support" in kind,
        X=np.array([[3.0]]) if kind == "linear_support" else None,
        offset=np.array([-2.0]) if "support" in kind else None,
        X_scale=np.ones((1, 1)) if kind == "scaled_support" else None,
    ).matrices
    anchor, point = np.array([2.0, 4.0, 0.0]), np.array([2.0, 4.0, 0.0])
    if kind == "bound":
        cm = replace(cm, A_ineq=np.array([[1.0, 0.0, 0.0]]), b_ineq=np.array([2.0]))
        point[0] -= 2 * violation
    elif kind == "monotonicity":
        point[:2] = [2.0, 2.0 - 2 * violation]
    elif kind == "linear_support":
        point[0] -= 4 * violation
    else:
        # At the common anchor max(1, |g|, ||J||_1) = 2.
        point[0] -= 2 * violation
    before = point.copy()
    result = gate.verify(point, 0.0, np.zeros(3), cm, anchor)
    assert result["verdict"] == verdict
    assert_allclose(point, before, atol=0, rtol=0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("link", ["normal", "laplace"])
@pytest.mark.parametrize("raw_success", [False, True])
@pytest.mark.parametrize("stationary", [False, True])
def test_raw_status_cannot_decide_convergence(
    solver, link, raw_success, stationary, script_solvers
):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    scale = y.std() if link == "normal" else np.mean(np.abs(y - y.mean()))
    theta = (
        np.array([-y.mean(), 1.0 - y.mean()]) / scale
        if stationary
        else np.array([0.0, 1.0])
    )
    message = {
        "auglag": "stalled",
        "slsqp": "ftol termination",
        "trust-constr": "xtol termination",
    }[solver]

    def scipy(*a, **kw):
        return OptimizeResult(
            x=theta.copy(),
            fun=0.0,
            success=raw_success,
            status=2,
            message=message,
            nit=1,
        )

    def auglag(*a, **kw):
        return AugLagResult(
            theta.copy(),
            0.0,
            1,
            1,
            raw_success,
            0.0,
            message,
            np.zeros(0),
            np.zeros(1),
            1.0,
        )

    script_solvers(minimize=scipy, auglag=auglag)
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)),
        y,
        config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
        base_distribution=link,
    )
    assert result.converged == stationary
    assert result.raw_success == raw_success
    assert result.raw_status == (None if solver == "auglag" else 2)
    assert result.solver_message == message
    assert_allclose(result.theta, theta, atol=0, rtol=0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("path", PATHS)
def test_real_paths_match_independent_gate(solver, path):
    basis, y, kwargs, pins, prob, _ = problem(path, np.linspace(0.5, 1.5, 40))
    result = opt.optimize(
        basis,
        y,
        config=opt.OptimizerConfig(solver=solver, fixed_params=pins, random_state=0),
        **kwargs,
    )
    out = S.accept(prob, result.theta)
    expected, convex, mfcq = out["strict"], out["convex"], out["mfcq"]
    # ADR 0015: the library gate verifies under LICQ (the strict verdict) or
    # MFCQ (the MFCQ certificate); the convex KKT certificate stays test-only.
    library_cq = {"accepted": "LICQ"}.get(expected["verdict"]) or (
        "MFCQ" if mfcq["verdict"] == "certified" else None
    )
    assert result.converged == (library_cq is not None), (
        result.verification,
        expected,
        mfcq,
    )
    if library_cq is not None:
        assert result.verification["constraint_qualification"] == library_cq
    # ADR 0009: only unscaled exponential exact/right paths are convex; strict
    # acceptance of an in-class point implies the certificate.
    in_class = path in ("exponential_shift", "exponential_interaction")
    assert (convex["verdict"] != "out of class") == in_class, convex
    if in_class and expected["verdict"] == "accepted":
        assert convex["verdict"] == "certified", convex
    # ADR 0011: every path is smooth on its feasible set, and strict acceptance
    # (full rank, so LICQ) implies the MFCQ certificate.
    assert mfcq["verdict"] != "out of class", mfcq
    if expected["verdict"] == "accepted":
        assert mfcq["verdict"] == "certified", mfcq


# Frozen returned points from the start-contract investigation, not rerun solver
# trajectories. Provenance and exact data hashes accompany every point.
REPORTING = json.loads(
    (Path(__file__).parent / "fixtures/convergence_reporting.json").read_text()
)


@pytest.mark.parametrize(
    "record", REPORTING, ids=lambda r: r["case"] + ":" + r["route"]
)
def test_fifteen_false_success_reporting_fixtures(record, script_solvers):
    rng = np.random.default_rng(record["seed"])
    n = record["n"]
    X = rng.normal(size=(n, 2))
    xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.3 * xs[:, 0]))
    offset = {
        "zero": None,
        "pos": np.full(n, 0.5),
        "neg": np.full(n, -0.5),
        "varying": np.random.default_rng(1000 + record["seed"]).normal(0.0, 0.3, n),
    }[record["offset"]]
    scaling = xs if record["rows"] == "scaled" else None
    digest = hashlib.sha256(
        b"".join(
            np.ascontiguousarray(a).tobytes()
            for a in (
                y,
                X,
                scaling if scaling is not None else np.zeros(0),
                offset if offset is not None else np.zeros(0),
            )
        )
    ).hexdigest()
    assert digest == record["data_sha256"]
    theta = np.array(record["theta"])
    script_solvers(
        minimize=lambda *a, **kw: OptimizeResult(
            x=theta.copy(),
            fun=0.0,
            success=True,
            status=record["raw_status"],
            message=record["raw_message"],
            nit=1,
        ),
    )
    result = opt.optimize(
        BernsteinBasis(6, tuple(record["support"])),
        y,
        X=X,
        scaling=scaling,
        offset=offset,
        base_distribution="exponential",
        config=opt.OptimizerConfig(solver="trust-constr", max_restarts=0, polish=False),
    )
    assert result.raw_success
    assert not result.converged
    assert result.verification["verdict"] in ("rejected", "inconclusive")
    assert_allclose(result.theta, theta, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Laplace kinks are judged by the kink certificate (ADR 0018; the points of
# #205 and contract #181, which were reported unverified before)
# ---------------------------------------------------------------------------

KINK_REJECTED = "kink certificate: first-order gates fail at every activity threshold"
KINK_VERIFIED = "kink certificate: all first-order gates pass"
UNIT = BernsteinBasis(1, (0.0, 1.0))


def _raw_success(theta, message="raw success", free=None):
    """Solvers that all return ``theta`` with raw success.

    The SciPy shift path optimises only the unpinned entries ``free``.
    """
    x = theta if free is None else theta[free]
    return Solvers(
        minimize=lambda *a, **kw: OptimizeResult(
            x=x.copy(), fun=0.0, success=True, status=0, message=message, nit=1
        ),
        auglag=lambda *a, **kw: AugLagResult(
            theta=theta.copy(),
            fun=0.0,
            n_outer_iter=1,
            n_inner_iter=1,
            converged=True,
            kkt_residual=0.0,
            message=message,
            lambda_eq=np.zeros(0),
            mu_ineq=np.zeros(0),
            rho_final=1.0,
        ),
    )


def _assert_kink_verdict(result, theta, verdict):
    assert result.raw_success
    assert result.solver_message == "raw success"
    assert result.converged == (verdict == "verified")
    evidence = result.verification
    assert evidence["certificate"] == "kink"
    assert evidence["verdict"] == verdict
    assert evidence["reason"] == (
        KINK_VERIFIED if verdict == "verified" else KINK_REJECTED
    )
    assert_allclose(result.theta, theta, atol=0, rtol=0)


# One exact row at y = 0 with theta_1 = s pinned: h = t := theta_0 and
# h' = s - t, so f(t) = |t| + log 2 - log(s - t) = |t| + t / s + O(t^2).
# A second row at y = 0.5 with offset -10 has h < 0 and adds
# -(t + s) / 2 + 10 - log(s - t), so with weights (w0, w1) the derivative
# chosen through sign(0) = 0 is (w0 + w1) / s - w1 / 2. The kink row's weight
# at a stationary point is minus that slope over w0; a slope beyond w0 leaves
# [-1, 1], and the point is refused.
KINKS = {
    # |t| + 0.5 t: a minimum at the kink, which the chosen slope 0.5 rejects.
    "stationary": ([0.0], None, None, 2.0, 0.5, "verified", -0.5),
    # |t| + 2 t: descent to the left, so the kink is not a minimum.
    "descent": ([0.0], None, None, 0.5, 2.0, "rejected", -1.0),
    # Exact rows whose chosen slope vanishes: the smooth gate alone accepts.
    "chosen_zero": (
        [0.0, 0.5], [0.0, -10.0], [1.0, 1.0], 4.0, 0.0, "verified", 0.0,
    ),
    "chosen_zero_weighted": (
        [0.0, 0.5], [0.0, -10.0], [3.0, 1.0], 8.0, 0.0, "verified", 0.0,
    ),
    # Slope 4 / 2 - 1 / 2 = 1.5 on a row of weight 3: s = -0.5.
    "weighted": (
        [0.0, 0.5], [0.0, -10.0], [3.0, 1.0], 2.0, 1.5, "verified", -0.5,
    ),
}  # fmt: skip


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", list(KINKS))
def test_laplace_analytic_kinks_get_the_kink_certificate(solver, case):
    y_list, offset_list, weight_list, s, slope, verdict, weight = KINKS[case]
    y = np.array(y_list)
    offset = None if offset_list is None else np.array(offset_list)
    weights = None if weight_list is None else np.array(weight_list)
    theta = np.array([0.0, s])
    _, grad = negative_log_likelihood(
        theta,
        UNIT,
        y,
        gradient=True,
        base_distribution="laplace",
        weights=weights,
        offset=offset,
    )
    assert grad[0] == pytest.approx(slope, abs=1e-15)

    with using_solvers(_raw_success(theta, free=[0])):
        result = opt.optimize(
            UNIT,
            y,
            config=opt.OptimizerConfig(
                solver=solver, max_restarts=0, polish=False, fixed_params={1: s}
            ),
            base_distribution="laplace",
            weights=weights,
            offset=offset,
        )
    _assert_kink_verdict(result, theta, verdict)
    for row in result.verification["per_threshold"].values():
        assert row["kink_rows"].tolist() == [0]
        assert_allclose(row["kink_weights"], [weight], atol=1e-14)


@pytest.mark.parametrize("solver", SOLVERS)
def test_laplace_interaction_kink_off_the_optimum_is_rejected(solver):
    basis = InteractionBasis(UNIT, BernsteinBasis(1, (0.0, 1.0)))
    # Monotone Theta with h(0 | x = 0.5) = (Theta_00 + Theta_01) / 2 = 0. The
    # kink moves Theta_0 only, and -log h' descends in Theta_1.
    theta = np.array([-1.0, 1.0, 2.0, 3.0])
    with using_solvers(_raw_success(theta)):
        result = opt.optimize(
            basis,
            np.array([0.0]),
            X=np.array([[0.5]]),
            config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
            base_distribution="laplace",
        )
    _assert_kink_verdict(result, theta, "rejected")


def _symmetric_censored_laplace_data():
    """Mixed censoring symmetric under y -> 1 - y, with endpoints at 0.5.

    Left, right and interval rows end at 0.5; the exact rows lie at 0.25 and
    0.75. The interval log-likelihood is concave for the log-concave Laplace
    density, so the MLE of h(y) = theta_0 (1 - y) + theta_1 y is symmetric:
    theta = (-s, s), and h vanishes exactly at those endpoints.
    """
    lower = np.array([0.1, 0.5, 0.2, 0.5, -np.inf, 0.5, 0.25, 0.75, 0.3, 0.55])
    upper = np.array([0.5, 0.9, 0.5, 0.8, 0.5, np.inf, 0.25, 0.75, 0.45, 0.7])
    exact = np.where(lower == upper, lower, np.nan)
    return CensoredData(exact=exact, lower=lower, upper=upper)


@pytest.mark.parametrize("solver", SOLVERS)
def test_laplace_zero_censoring_endpoints_use_the_ordinary_gate(solver):
    y = _symmetric_censored_laplace_data()
    direction = np.array([-1.0, 1.0])

    def slope(s):
        _, grad = negative_log_likelihood(
            s * direction,
            UNIT,
            y,
            censoring=CensoringType.INTERVAL,
            gradient=True,
            base_distribution="laplace",
        )
        return grad @ direction

    theta = brentq(slope, 0.1, 10.0, xtol=1e-14) * direction
    assert theta.sum() == 0.0
    assert _signs_resolved(theta, UNIT, y, None, None, None, None, {})

    fitted = opt.optimize(
        UNIT,
        y,
        censoring=CensoringType.INTERVAL,
        config=opt.OptimizerConfig(solver=solver, random_state=0),
        base_distribution="laplace",
    )
    assert fitted.converged, fitted.verification
    assert_allclose(fitted.theta, theta, rtol=1e-7)

    with using_solvers(_raw_success(theta)):
        exact_mle = opt.optimize(
            UNIT,
            y,
            censoring=CensoringType.INTERVAL,
            config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
            base_distribution="laplace",
        )
    assert exact_mle.converged
    assert exact_mle.verification["verdict"] == "verified"


# Rows: exact, right-censored at 0 and left-censored at 0.
@pytest.mark.parametrize(
    "theta,exact,weights,offset,smooth",
    [
        # An exact row at h = 0 makes mixed data a kink ...
        ([0.0, 1.0], 0.0, None, None, False),
        # ... unless it has zero weight; zero censored endpoints remain smooth.
        ([0.0, 1.0], 0.0, [0.0, 1.0, 1.0], None, True),
        # Exact rows on either side of zero are smooth.
        ([1e-5, 1.0], 0.0, None, None, True),
        ([-1e-5, 1.0], 0.0, None, None, True),
        # Cancellation within the rounding bound is unresolved, hence a kink.
        ([-1.0, 1.0], 0.5, None, [1e-17, 0.0, 0.0], False),
        ([-1.0, 1.0], 0.5, None, [1e-4, 0.0, 0.0], True),
    ],
)
def test_laplace_mixed_censoring_classification(theta, exact, weights, offset, smooth):
    y = CensoredData(
        exact=np.array([exact, np.nan, np.nan]),
        lower=np.array([exact, 0.0, -np.inf]),
        upper=np.array([exact, np.inf, 0.0]),
    )
    assert (
        _signs_resolved(
            np.array(theta),
            UNIT,
            y,
            None,
            None if weights is None else np.array(weights),
            None if offset is None else np.array(offset),
            None,
            {},
        )
        == smooth
    )


@pytest.mark.parametrize("censored,smooth", [(False, False), (True, True)])
def test_truncated_laplace_classification(censored, smooth):
    # h(y) = y: truncation points at zero never make a kink; an exact row does.
    y = CensoredData.left_truncated(
        np.array([0.0, 0.5]), np.zeros(2), censored=np.array([censored, False])
    )
    assert (
        _signs_resolved(np.array([0.0, 1.0]), UNIT, y, None, None, None, None, {})
        == smooth
    )


def _family_laplace_exact():
    """The ``family_laplace_exact`` design of the solver audit (#174)."""
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 2))
    y = np.exp((X @ np.array([0.8, -0.5]) + rng.logistic(size=n)) / 3.0)
    return BernsteinBasis(6, (0.0, float(y.max()) * 1.05)), y, X


# auglag's returned point from the package default start in
# research/solver-correctness-audit/results.json: theta_1 > theta_2.
LAPLACE_VIOLATION_THETA = np.array(
    [
        -3.0632400798785526,
        7.803457240408442,
        7.767545703001449,
        7.739310046171434,
        7.727251048670727,
        7.733678951679868,
        8.900267519240295,
        -0.7181560597216787,
        0.35260150808016877,
    ]
)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("force_kink", [False, True])
def test_historical_laplace_primal_violation_stays_rejected(
    solver, force_kink, monkeypatch
):
    basis, y, X = _family_laplace_exact()
    theta = LAPLACE_VIOLATION_THETA
    value = negative_log_likelihood(theta, basis, y, X, base_distribution="laplace")
    assert value / y.size == pytest.approx(0.8257330279153812, rel=1e-12)
    if force_kink:
        # An unresolved sign must not hide a demonstrated violation.
        real = opt.kink_point

        def unresolved(rows, t):
            point = real(rows, t)
            return replace(point, unresolved=np.ones_like(point.unresolved))

        monkeypatch.setattr(opt, "kink_point", unresolved)
    message = "Inner solver stalled"
    with (
        using_solvers(_raw_success(theta, message)),
        pytest.raises(
            RuntimeError, match="no finite, feasible candidate.*primal violation"
        ),
    ):
        opt.optimize(
            basis,
            y,
            X=X,
            config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
            base_distribution="laplace",
        )


def test_laplace_kink_fit_warns_with_raw_reason():
    theta = np.array([0.0, 0.5])  # the "descent" kink
    model = ConditionalTransformationModel(
        UNIT,
        base_distribution="laplace",
        optimizer_config=opt.OptimizerConfig(
            max_restarts=0, polish=False, fixed_params={1: 0.5}
        ),
    )
    scripted = _raw_success(theta, "raw backend success")
    with using_solvers(scripted), pytest.warns(ConvergenceWarning) as record:
        model.fit(np.array([0.0]))
    text = str(record[0].message)
    assert "raw backend success" in text
    assert KINK_REJECTED in text
    assert model.result_.raw_success
    assert not model.result_.converged


# ---------------------------------------------------------------------------
# ADR 0015 witnesses: real fits with dependent active rows
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def warnings_as_errors(category: type[Warning]) -> Iterator[None]:
    """Raise on ``category``, overriding the suite's ConvergenceWarning filter."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", category)
        yield


def _constant_offset_fit(n=1000, **config):
    """#227's vertex design: offset 0.2 puts every support row on its bound."""
    from mltpy import MLT

    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2))
    rng.normal(size=(n, 1))  # the scaled variant's column; keeps the draws aligned
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    model = MLT(
        order=6,
        support=(0.0, float(y.max()) * 1.01),
        base_distribution="exponential",
        optimizer_config=opt.OptimizerConfig(random_state=0, **config),
    )
    return model.fit(y, X, offset=np.full(n, 0.2))


def test_constant_offset_vertex_fit_is_verified_under_mfcq(recwarn):
    model = _constant_offset_fit()
    result = model.result_
    assert not [w for w in recwarn if issubclass(w.category, ConvergenceWarning)]
    assert result.converged and result.n_restarts == 0
    v = result.verification
    assert v["constraint_qualification"] == "MFCQ"
    # Every support row (and so more rows than coefficients) is active.
    active = v["per_threshold"]["1e-07"]["active"]
    assert active.size > model.theta_.size
    assert min(v["t_star"].values()) == pytest.approx(0.16, abs=0.01)
    # It ranks as verified among candidates.
    nll = -result.log_likelihood
    assert _candidate_rank(nll, v) == CandidateRank(CertificateClass.VERIFIED, nll)


def test_inference_on_an_mfcq_verified_fit_is_not_unverified():
    model = _constant_offset_fit()
    with pytest.warns(UserWarning) as record:
        model.vcov()
        model.confint()
    # Only ADR 0014's ridge warning: no #229 unverified-fit warning.
    assert record and all(
        not issubclass(w.category, ConvergenceWarning) for w in record
    )
    assert all("not invertible" in str(w.message) for w in record)


def test_profile_refits_at_an_mfcq_vertex_pass_the_refit_gate(monkeypatch):
    # brentq starts at the anchor v = β̂_j = 0, whose pinned refit is the
    # all-active vertex again: only MFCQ lets that refit pass the gate.
    model = _constant_offset_fit()
    p = model.theta_.size
    seen = []
    real = opt.verify

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out.get("constraint_qualification"))
        return out

    monkeypatch.setattr(opt, "verify", spy)
    with warnings_as_errors(ConvergenceWarning):
        ci = model.confint(parm=[p - 2, p - 1], type="profile")
    assert np.isfinite(ci).all()
    assert np.all(ci[:, 0] < model.theta_[-2:]) and np.all(model.theta_[-2:] < ci[:, 1])
    assert "MFCQ" in seen


@pytest.mark.parametrize("solver", ["auglag", "slsqp"])
@pytest.mark.parametrize(
    "case",
    [
        "coverage_interval_shift_False_offset_-0.2",
        "coverage_interval_shift_False_offset_+0.2",
        "coverage_interval_shift_True_offset_-0.2",
        "coverage_interval_shift_True_offset_+0.2",
    ],
)
def test_nonzero_offset_interval_designs_are_verified_under_mfcq(case, solver):
    """ADR 0011, Decision 7's four designs report ``converged=True`` (ADR 0015)."""
    from test_solver_checker import exp_offset_harness, exp_offset_problems

    harness = exp_offset_harness()
    design, prob = exp_offset_problems()[case]
    kwargs = harness.fit_kwargs(design)
    model = ConditionalTransformationModel(
        design["basis"],
        censoring=CensoringType.INTERVAL,
        optimizer_config=opt.OptimizerConfig(solver=solver, random_state=0),
        base_distribution="exponential",
        scaling=kwargs["scaling"],
    )
    with warnings_as_errors(ConvergenceWarning):
        model.fit(design["y"], X=design["X"], offset=design["offset"])
    result = model.result_
    assert result.converged and result.n_restarts == 0
    assert result.verification["constraint_qualification"] == "MFCQ"
    # The test checker certifies the same point.
    assert S.certify_mfcq(prob, result.theta)["verdict"] == "certified"


# ---------------------------------------------------------------------------
# Which points have kink rows (ADRs 0017 and 0018)
# ---------------------------------------------------------------------------


# One exact row at y = 0 with theta_1 = s pinned, so h = theta_0; a second
# exact row at y = 1 has h = s.
@pytest.mark.parametrize(
    "theta0,weights,pins,near",
    [
        (0.0, None, {}, True),
        (5e-7, None, {}, True),
        (-1e-6, None, {}, True),  # the band is closed
        (2e-6, None, {}, False),
        (0.0, [0.0, 1.0], {}, False),  # zero weight
        (0.0, None, {0: 0.0}, False),  # a pinned row is a constant
    ],
)
def test_laplace_kink_row_classification(theta0, weights, pins, near):
    assert (
        _has_kink_row(
            np.array([theta0, 1.0]),
            UNIT,
            np.array([0.0, 1.0]),
            None,
            None if weights is None else np.array(weights),
            None,
            None,
            pins,
        )
        == near
    )


def test_laplace_kink_rows_ignore_censored_rows():
    y = CensoredData(
        exact=np.array([np.nan, 1.0]),
        lower=np.array([0.0, 1.0]),
        upper=np.array([np.inf, 1.0]),
    )
    theta = np.array([0.0, 1.0])
    assert not _has_kink_row(theta, UNIT, y, None, None, None, None, {})


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("theta0,near", [(5e-7, True), (-5e-7, True), (2e-6, False)])
def test_laplace_descent_near_the_kink_is_rejected(solver, theta0, near):
    # The "descent" kink: f(t) = |t| + 2 t near 0 with theta_1 = 0.5 pinned.
    # Off the roundoff band the smooth gate applies and rejects (slope 1 or 3).
    # Within 1e-6 the kink certificate judges the point and rejects it too.
    s = 0.5
    theta = np.array([theta0, s])
    assert _signs_resolved(theta, UNIT, np.array([0.0]), None, None, None, None, {1: s})
    with using_solvers(_raw_success(theta, free=[0])):
        result = opt.optimize(
            UNIT,
            np.array([0.0]),
            config=opt.OptimizerConfig(
                solver=solver, max_restarts=0, polish=False, fixed_params={1: s}
            ),
            base_distribution="laplace",
        )
    assert not result.converged
    assert not any(row["pass"] for row in result.verification["per_threshold"].values())
    assert result.verification["verdict"] == "rejected"
    assert result.verification.get("certificate") == ("kink" if near else None)


@pytest.mark.parametrize("solver", SOLVERS)
def test_laplace_interaction_descent_near_the_kink_is_rejected(solver):
    basis = InteractionBasis(UNIT, BernsteinBasis(1, (0.0, 1.0)))
    # h(0 | x = 0.5) = (Theta_00 + Theta_01) / 2 = 4e-7: near, not on, the kink.
    theta = np.array([-1.0, 1.0 + 8e-7, 2.0, 3.0])
    with using_solvers(_raw_success(theta)):
        result = opt.optimize(
            basis,
            np.array([0.0]),
            X=np.array([[0.5]]),
            config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
            base_distribution="laplace",
        )
    assert not result.converged
    assert result.verification["verdict"] == "rejected"
    assert result.verification["reason"] == KINK_REJECTED
