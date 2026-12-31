"""The library gate's kink certificate (ADR 0018).

The analytic calibration objectives ``½ θᵀHθ + gᵀθ + Σ wᵢ|aᵢᵀθ − cᵢ|`` are the
test checker's (``S.QuadraticKink``, ADR 0017). Each point goes through
``_verify_point``, so the order of the gates is tested with the certificate,
and the checker's own kink certificate judges the same point independently.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any  # heterogeneous certificate records

import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult
from test_solver_checker import abs_plus_linear, kink_problem, two_coordinate_kink

import mltpy._convergence as gate
import mltpy.optimizer as opt
from mltpy._attempt import (
    UNUSABLE,
    CandidateRank,
    CertificateClass,
    _candidate_rank,
)
from mltpy._kink import LaplaceKinkRows
from mltpy.constraints import ConstraintMatrices

TAUS = ["1e-08", "1e-07", "1e-06"]
PASS = "kink certificate: all first-order gates pass"
FAIL = "kink certificate: first-order gates fail at every activity threshold"
DEPENDS = "kink certificate: pass/fail depends on activity threshold"


def kink_gate(prob: S.Problem, pins: tuple[int, ...] = ()) -> gate.KinkGate:
    """The gate's view of an analytic kink problem."""
    d = prob.definition
    assert isinstance(d, S.QuadraticKink)
    free = np.ones(d.g.size, dtype=np.bool_)
    free[list(pins)] = False
    m = d.c.size
    rows = LaplaceKinkRows(
        B=d.a,
        X=np.zeros((m, 0)),
        S=None,
        offset=-d.c,
        weights=d.w / prob.W,
        rows=np.arange(m),
        free=free,
    )
    return gate.KinkGate(rows, lambda t: (d.H @ t + d.g) / prob.W)


def verdict(prob: S.Problem, theta: Any, pins: tuple[int, ...] = ()) -> Any:
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d)
    return opt._verify_point(
        np.asarray(theta, dtype=np.float64),
        prob.f_lib,
        cm,
        prob.anchor,
        prob.W,
        kink=kink_gate(prob, pins),
    )


def checker(prob: S.Problem, theta: Any) -> str:
    return str(S.certify_kink(prob, np.asarray(theta, dtype=np.float64))["verdict"])


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight", [1e-8, 1.0, 1e8])
def test_minimum_on_the_kink_is_verified_with_its_weight(weight: float) -> None:
    """|t| + 0.5 t at 0: s = -0.5 at every threshold, on any weight scale."""
    prob = kink_problem(abs_plus_linear(0.5), weight=weight)
    out = verdict(prob, [0.0])
    assert (out["verdict"], out["reason"]) == ("verified", PASS)
    assert out["certificate"] == "kink"
    assert out["constraint_qualification"] == "LICQ"
    assert out["primal_violation"] == 0.0
    assert list(out["per_threshold"]) == TAUS
    for row in out["per_threshold"].values():
        assert row["kink_rows"].tolist() == [0]
        assert_allclose(row["kink_weights"], [-0.5], rtol=1e-12)
        assert row["stationarity"] <= 1e-15
    assert checker(prob, [0.0]) == "certified"
    # It ranks with smooth verified points, by F.
    assert _candidate_rank(3.0, out) == CandidateRank(CertificateClass.VERIFIED, 3.0)


@pytest.mark.parametrize("slope", [1.5, -1.5])
def test_weight_outside_the_box_is_rejected(slope: float) -> None:
    """The weight would be ∓1.5. Bounded at ∓1, it leaves 0.5 unexplained."""
    prob = kink_problem(abs_plus_linear(slope))
    out = verdict(prob, [0.0])
    assert (out["verdict"], out["reason"]) == ("rejected", FAIL)
    assert out["certificate"] == "kink"
    for row in out["per_threshold"].values():
        assert_allclose(row["kink_weights"], [-np.sign(slope)])
        assert row["stationarity"] == pytest.approx(0.5)
    assert checker(prob, [0.0]) == "not certified"
    assert _candidate_rank(3.0, out) == CandidateRank(CertificateClass.UNVERIFIED, 3.0)


@pytest.mark.parametrize("edge", [1.0, -1.0])
def test_weight_on_the_edge_of_the_box_is_verified(edge: float) -> None:
    """|t| ± t is flat on one side of 0, so 0 is a minimum with |s| = 1."""
    out = verdict(kink_problem(abs_plus_linear(edge)), [0.0])
    assert out["verdict"] == "verified"
    assert_allclose(out["per_threshold"]["1e-08"]["kink_weights"], [-edge])


@pytest.mark.parametrize(
    "t,expected,counts",
    [
        (5e-9, "verified", [1, 1, 1]),
        (-5e-9, "verified", [1, 1, 1]),
        (5e-8, "inconclusive", [0, 1, 1]),
        (5e-7, "inconclusive", [0, 0, 1]),
        (-5e-7, "inconclusive", [0, 0, 1]),
    ],
)
def test_threshold_dependent_point_is_inconclusive(
    t: float, expected: str, counts: list[int]
) -> None:
    """A row between two thresholds is a smooth row at the tighter one."""
    prob = kink_problem(abs_plus_linear(0.5))
    out = verdict(prob, [t])
    assert out["verdict"] == expected
    assert out["reason"] == (PASS if expected == "verified" else DEPENDS)
    rows = list(out["per_threshold"].values())
    assert [row["kink_rows"].size for row in rows] == counts
    assert [row["pass"] for row in rows] == [bool(c) for c in counts]
    assert (checker(prob, [t]) == "certified") == (expected == "verified")


def test_off_kink_row_keeps_its_signed_gradient() -> None:
    """|t1| + |t2 − 1| + 0.5 t1 + t2 at (0, 0): the second row has h = −1.

    Its −∇h cancels the +1 of t2's slope. A dropped or wrong sign would not.
    """
    d = S.QuadraticKink(
        np.zeros((2, 2)), np.array([0.5, 1.0]), np.eye(2), np.array([0.0, 1.0]),
        np.ones(2),
    )  # fmt: skip
    out = verdict(kink_problem(d), [0.0, 0.0])
    assert out["verdict"] == "verified"
    assert out["per_threshold"]["1e-08"]["kink_rows"].tolist() == [0]


def test_far_from_the_kink_the_smooth_gate_decides() -> None:
    """At |h| = 2e-6 there is no kink row: today's smooth verdict, unlabelled."""
    out = verdict(kink_problem(abs_plus_linear(0.5)), [2e-6])
    assert out["verdict"] == "rejected"
    assert out["reason"] == "first-order gates fail at every activity threshold"
    assert "certificate" not in out


def test_smooth_pass_beside_the_kink_stays_verified_as_before() -> None:
    """|t| − t at 5e-7 is smooth there with zero slope: no certificate runs."""
    prob = kink_problem(abs_plus_linear(-1.0))
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d)
    theta = np.array([5e-7])
    out = verdict(prob, theta)
    assert out["verdict"] == "verified"
    assert "certificate" not in out
    np.testing.assert_equal(
        out, opt._verify_point(theta, prob.f_lib, cm, prob.anchor, prob.W)
    )


def test_infeasible_point_stays_rejected() -> None:
    """Stationary on the kink, but t >= 1e-6 fails."""
    prob = replace(
        kink_problem(abs_plus_linear(0.5), A=np.ones((1, 1))), b=np.array([1e-6])
    )
    out = verdict(prob, [0.0])
    assert (out["verdict"], out["reason"]) == ("rejected", "primal violation > 1e-8")
    assert "certificate" not in out
    assert _candidate_rank(0.0, out) == UNUSABLE
    # The certificate itself refuses an infeasible point too.
    k = kink_gate(prob)
    theta = np.zeros(1)
    direct = gate.verify_kink(
        theta,
        k.smooth_gradient(theta),
        gate.kink_point(k.rows, theta),
        ConstraintMatrices(prob.A, prob.b, prob.C, prob.d),
        prob.anchor,
    )
    assert (direct["verdict"], direct["reason"]) == (
        "rejected",
        "primal violation > 1e-8",
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_point_is_rejected_by_the_certificate_itself(bad: float) -> None:
    """The finite-θ check is the smooth gate's, whoever asks (#332).

    ``_verify_point`` stops at the smooth gate there, so only a direct call
    reaches the certificate with such a point.
    """
    prob = kink_problem(abs_plus_linear(0.5), A=np.ones((1, 1)))
    k = kink_gate(prob)
    theta = np.array([bad])
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d)
    smooth = gate.verify(theta, 0.0, np.zeros(1), cm, prob.anchor)
    point = gate.kink_point(k.rows, theta)
    out = gate.verify_kink(theta, np.zeros(1), point, cm, prob.anchor)
    assert out["verdict"] == smooth["verdict"] == "rejected"
    assert out["reason"] == smooth["reason"]
    assert out["certificate"] == "kink"


@pytest.mark.parametrize(
    "bad_at,reason",
    [
        ("point", "constraint check failed: nonfinite constraint values or Jacobian"),
        ("anchor", "constraint check failed: nonfinite nonlinear anchor scale"),
    ],
)
def test_nonfinite_row_values_are_inconclusive(bad_at: str, reason: str) -> None:
    """A row that overflows at a finite θ shows nothing, on either certificate."""
    theta, anchor = np.zeros(1), np.ones(1)
    bad = {"point": theta, "anchor": anchor}[bad_at]

    def overflowing(t: Any) -> Any:
        return np.where(t == bad, np.inf, 1.0), np.ones((1, 1))

    empty = np.zeros((0, 1))
    cm = ConstraintMatrices(empty, np.zeros(0), empty, np.zeros(0), overflowing)
    k = kink_gate(kink_problem(abs_plus_linear(0.5)))
    smooth = gate.verify(theta, 0.0, np.zeros(1), cm, anchor)
    kink = gate.verify_kink(
        theta, k.smooth_gradient(theta), gate.kink_point(k.rows, theta), cm, anchor
    )
    for out in (smooth, kink):
        assert (out["verdict"], out["reason"]) == ("inconclusive", reason)
    assert gate.primal_violation(theta, cm, anchor) == np.inf


# ---------------------------------------------------------------------------
# Kink rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a,g",
    [
        # Duplicate rows: 2|t| + 0.5 t; s1 + s2 = -0.5 has a line of solutions.
        (np.array([[1.0], [1.0]]), np.array([0.5])),
        # p + 1 = 3 rows through the vertex 0 of R².
        (np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([0.1, -0.2])),
    ],
)
def test_dependent_kink_rows_need_no_constraint_qualification(a: Any, g: Any) -> None:
    p, m = g.size, len(a)
    d = S.QuadraticKink(np.zeros((p, p)), g, a, np.zeros(m), np.ones(m))
    prob = kink_problem(d)
    out = verdict(prob, np.zeros(p))
    assert (out["verdict"], out["reason"]) == ("verified", PASS)
    assert out["constraint_qualification"] == "LICQ"  # no constraint row at all
    for row in out["per_threshold"].values():
        assert row["kink_rows"].size == m
        assert np.all(np.abs(row["kink_weights"]) <= 1)
        assert_allclose(a.T @ row["kink_weights"], -g, atol=1e-14)
    assert checker(prob, np.zeros(p)) == "certified"


@pytest.mark.parametrize("slope,expected", [(0.5, "verified"), (1.5, "rejected")])
def test_pinned_constant_row_is_not_a_kink_row(slope: float, expected: str) -> None:
    """|t1| + slope·t1 + |t2| + 7 t2 with t2 pinned at 0.

    The second row is a constant of the fit. It is no kink row, it makes no
    sign unresolved, and the pin's multiplier takes its slope.
    """
    d = S.QuadraticKink(
        np.zeros((2, 2)), np.array([slope, 7.0]), np.eye(2), np.zeros(2), np.ones(2)
    )
    prob = kink_problem(d, C=np.array([[0.0, 1.0]]))
    out = verdict(prob, [0.0, 0.0], pins=(1,))
    assert out["verdict"] == expected
    for row in out["per_threshold"].values():
        assert row["kink_rows"].tolist() == [0]
    point = gate.kink_point(kink_gate(prob, pins=(1,)).rows, np.zeros(2))
    assert point.movable.tolist() == [True, False]
    assert point.unresolved.tolist() == [True, False]


def test_only_constant_rows_leave_the_smooth_gate_in_charge() -> None:
    d = S.QuadraticKink(
        np.eye(2), np.array([0.5, 7.0]), np.array([[0.0, 1.0]]), np.zeros(1), np.ones(1)
    )
    prob = kink_problem(d, C=np.array([[0.0, 1.0]]))
    out = verdict(prob, [-0.5, 0.0], pins=(1,))
    assert out["verdict"] == "verified"
    assert "certificate" not in out


# ---------------------------------------------------------------------------
# Unresolved signs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slope", [0.5, 1.0, -1.0, 1.5])
def test_unresolved_row_beyond_the_tightest_threshold_is_inconclusive(
    slope: float,
) -> None:
    """|t − c| with c = 1e8: the rounding bound is 5e-7, and h = 6e-8.

    The row's sign is unknown, but the row is not a kink row at 1e-8, so
    neither gate applies, whatever either would say.
    """
    c = 1e8
    d = replace(abs_plus_linear(slope), c=np.array([c]))
    prob = kink_problem(d)
    theta = np.array([np.nextafter(np.nextafter(c, 2 * c), 2 * c)])
    point = gate.kink_point(kink_gate(prob).rows, theta)
    assert 1e-8 < point.h[0] < 1e-7
    assert point.unresolved.all() and point.unresolved_off_kink
    out = verdict(prob, theta)
    assert out["verdict"] == "inconclusive"
    assert out["reason"].startswith("unverified: unresolved roundoff at a Laplace")
    assert "certificate" not in out


@pytest.mark.parametrize("ulps", [-1, 0, 1])
def test_sign_at_roundoff_does_not_move_the_verdict(ulps: int) -> None:
    """A kink row's sign is never used, so h may round to either side of 0."""
    d = replace(abs_plus_linear(0.5), c=np.array([1.0]))
    prob = kink_problem(d)
    theta = np.array([np.nextafter(1.0, 1.0 + ulps) if ulps else 1.0])
    assert np.sign(gate.kink_point(kink_gate(prob).rows, theta).h[0]) == ulps
    out = verdict(prob, theta)
    assert out["verdict"] == "verified"
    assert_allclose(out["per_threshold"]["1e-08"]["kink_weights"], [-0.5])


def test_smooth_pass_at_an_unresolved_kink_row_gets_the_certificate() -> None:
    """|t| at 0: the library's sign(0) = 0 gives a zero gradient.

    The smooth gate would pass, but it does not apply there (Decision 4).
    """
    out = verdict(kink_problem(abs_plus_linear(0.0)), [0.0])
    assert out["verdict"] == "verified"
    assert out["certificate"] == "kink"


def test_nan_row_is_unresolved() -> None:
    rows = kink_gate(kink_problem(abs_plus_linear(0.5))).rows
    point = gate.kink_point(rows, np.array([np.nan]))
    assert point.unresolved.all() and point.unresolved_off_kink
    assert not point.has_kink_row
    out = verdict(kink_problem(abs_plus_linear(0.5)), [np.nan])
    assert out["verdict"] == "rejected"


# ---------------------------------------------------------------------------
# Constraint qualification, on the constraint rows only
# ---------------------------------------------------------------------------


def test_active_constraint_with_a_kink_row() -> None:
    """|t1| + 0.5 t1 + t2 under t2 >= 0."""
    prob = kink_problem(two_coordinate_kink(), A=np.array([[0.0, 1.0]]))
    out = verdict(prob, np.zeros(2))
    assert (out["verdict"], out["constraint_qualification"]) == ("verified", "LICQ")
    for row in out["per_threshold"].values():
        assert row["active"].tolist() == [0]
        assert_allclose(row["mu_ineq"], [1.0])
        assert_allclose(row["kink_weights"], [-0.5])


def test_dependent_constraint_rows_qualify_under_mfcq() -> None:
    """Duplicate active bounds t2 >= 0 fail LICQ; MFCQ holds with t* = 1."""
    A = np.array([[0.0, 1.0], [0.0, 1.0]])
    prob = kink_problem(two_coordinate_kink(), A=A)
    out = verdict(prob, np.zeros(2))
    assert (out["verdict"], out["reason"]) == ("verified", PASS)
    assert out["constraint_qualification"] == "MFCQ"
    for row in out["per_threshold"].values():
        assert row["t_star"] == pytest.approx(1.0)
    assert checker(prob, np.zeros(2)) == "certified"


def test_mfcq_point_that_is_not_stationary_is_rejected() -> None:
    d = replace(two_coordinate_kink(), g=np.array([1.5, 1.0]))
    prob = kink_problem(d, A=np.array([[0.0, 1.0], [0.0, 1.0]]))
    out = verdict(prob, np.zeros(2))
    assert (out["verdict"], out["reason"]) == ("rejected", FAIL)
    assert out["constraint_qualification"] == "MFCQ"


@pytest.mark.parametrize("slope", [0.5, 1.5])
def test_failed_constraint_qualification_is_inconclusive(slope: float) -> None:
    """t2 >= 0 and −t2 >= 0: t* = 0, so even a failed gate shows nothing."""
    d = replace(two_coordinate_kink(), g=np.array([slope, 1.0]))
    prob = kink_problem(d, A=np.array([[0.0, 1.0], [0.0, -1.0]]))
    out = verdict(prob, np.zeros(2))
    assert out["verdict"] == "inconclusive"
    assert out["constraint_qualification"] is None
    assert out["reason"].startswith(
        "kink certificate: no constraint qualification: MFCQ margin t* < 0.001 "
        "at tau = 1e-08, 1e-07, 1e-06"
    )
    assert ("first-order gates fail" in out["reason"]) == (slope > 1)
    assert checker(prob, np.zeros(2)) == "not certified"


def test_dependent_equality_rows_are_inconclusive() -> None:
    C = np.array([[0.0, 1.0], [0.0, 2.0]])
    out = verdict(kink_problem(two_coordinate_kink(), C=C), np.zeros(2))
    assert out["verdict"] == "inconclusive"
    assert "equality and pin rows are linearly dependent" in out["reason"]


def test_constraint_qualification_is_per_threshold() -> None:
    """Two parallel rows, the second active only from 1e-7 on: LICQ, then MFCQ."""
    A = np.array([[0.0, 1.0], [0.0, 1.0]])
    prob = replace(kink_problem(two_coordinate_kink(), A=A), b=np.array([0.0, -5e-8]))
    out = verdict(prob, np.zeros(2))
    assert out["verdict"] == "verified"
    assert out["constraint_qualification"] == "MFCQ"
    assert ["t_star" in row for row in out["per_threshold"].values()] == [
        False,
        True,
        True,
    ]


# ---------------------------------------------------------------------------
# Failed solves
# ---------------------------------------------------------------------------


def test_failed_multiplier_solve_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = gate.lsq_linear
    prob = kink_problem(abs_plus_linear(0.5))

    def failing(M: Any, *args: Any, **kwargs: Any) -> Any:
        return OptimizeResult(success=False, x=np.zeros(M.shape[1]))

    monkeypatch.setattr(gate, "lsq_linear", failing)
    out = verdict(prob, [0.0])
    assert out["verdict"] == "inconclusive"
    assert out["reason"].startswith("kink certificate: multiplier check failed")
    monkeypatch.setattr(gate, "lsq_linear", real)
    assert verdict(prob, [0.0])["verdict"] == "verified"


def test_failed_mfcq_lp_is_inconclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gate, "linprog", lambda *a, **k: OptimizeResult(status=4, x=None)
    )
    A = np.array([[0.0, 1.0], [0.0, 1.0]])
    out = verdict(kink_problem(two_coordinate_kink(), A=A), np.zeros(2))
    assert out["verdict"] == "inconclusive"
    assert "MFCQ LP failed at tau = 1e-08, 1e-07, 1e-06" in out["reason"]


@pytest.mark.parametrize("fault", ["nonfinite", "raises"])
def test_unusable_smooth_gradient_is_inconclusive(fault: str) -> None:
    prob = kink_problem(abs_plus_linear(0.5))

    def smooth(t: Any) -> Any:
        if fault == "raises":
            raise FloatingPointError("overflow")
        return np.full(1, np.nan)

    out = opt._verify_point(
        np.zeros(1),
        prob.f_lib,
        ConstraintMatrices(prob.A, prob.b, prob.C, prob.d),
        prob.anchor,
        1.0,
        kink=replace(kink_gate(prob), smooth_gradient=smooth),
    )
    assert out["verdict"] == "inconclusive"
    assert out["reason"].startswith("kink certificate: ")
    assert "smooth gradient" in out["reason"]
