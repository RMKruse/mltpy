"""Shared pytest fixtures."""

import platform
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from typing import Any

import _survreg_residual_ref
import numpy as np
import pytest

# Witnesses recorded bit for bit on macOS arm64 (Accelerate, NumPy's arm64
# SIMD ``exp``/``log``). Elsewhere, last-bit differences in those routines
# change the drawn data (the hashes and draw checks), an LP end (−0.2 vs
# −0.20000000000000004), a calibrated finite-difference bound, or the rare
# solver trajectory the witness exists to reach. The tests are skipped off
# that platform, never loosened. Each entry is a node ID, or a prefix of one
# that ends before ``[`` or ``::``.
_MACOS_ARM64_WITNESSES = (
    "tests/test_confidence.py::"
    "test_profile_witness_rounding_past_the_floor_starts_from_it",
    "tests/test_convergence_gate.py::test_fifteen_false_success_reporting_fixtures",
    "tests/test_fixed_coefficients.py::TestRReference::test_data_is_the_issue_witness",
    "tests/test_fixed_coefficients.py::TestScaledForcedCoefficient::"
    "test_data_matches_the_writer",
    "tests/test_fixed_coefficients.py::TestScaledVertexProfile::"
    "test_range_end_is_the_floor",
    "tests/test_fixed_coefficients.py::TestScaledVertexProfile::"
    "test_theta0_interval_is_finite_from_the_floor",
    "tests/test_likelihood_oracle.py::"
    "test_ordinal_derivative_calibration[min_extreme_value]",
    "tests/test_optimizer_scipy_breakdown.py::test_witness_refit_survives_the_overflow",
    "tests/test_optimizer_search.py::"
    "test_witness_auglag_polish_rescues_an_unusable_linear_start_attempt",
    "tests/test_optimizer_solver_fallback.py::"
    "test_auglag_alone_stalls_at_its_start[linear]",
    "tests/test_optimizer_solver_fallback.py::"
    "test_fallback_returns_the_direct_trust_constr_fit[linear]",
    "tests/test_optimizer_solver_fallback.py::"
    "test_fallback_reuses_the_fit_problem[linear]",
    "tests/test_optimizer_solver_fallback.py::test_tie_keeps_auglag_point[linear]",
    "tests/test_optimizer_sparse_support.py::"
    "test_polish_removes_interaction_barrier_bias",
    "tests/test_optimizer_undefined_hessian.py::"
    "test_interaction_fit_survives_an_undefined_hessian",
    "tests/test_scaling_censoring.py::test_fixed_time_inputs_are_issue_draw",
    "tests/test_vcov.py::TestConsumersInheritRefusal::test_shallow_truncated_point",
    "tests/test_vcov.py::TestConsumersInheritRefusal::"
    "test_shallow_auglag_form_is_returned",
    "tests/test_vcov.py::TestConsumersInheritRefusal::"
    "test_no_wald_statistic_on_any_coordinate[trunc-shallow-information]",
    "tests/test_vcov.py::TestConsumersInheritRefusal::"
    "test_no_wald_statistic_on_any_coordinate[trunc-shallow-sandwich]",
    "tests/test_vcov.py::TestExponentialZeroVariance::test_diagonal_is_non_negative",
    "tests/test_vcov.py::TestProfileWhereVcovIsRefusedOrRidged::"
    "test_refused_vertex_theta0_ends_at_the_floor",
    "tests/test_vcov.py::TestTruncatedWitnessFollowsR",
    "tests/test_vcov.py::TestVerifiedNonPositiveDefiniteError::"
    "test_verified_without_active_rows_keeps_saddle_caveat",
    "tests/test_vcov.py::TestVerifiedNonPositiveDefiniteError::"
    "test_sandwich_se_splits_on_verdict",
)

_ON_MACOS_ARM64 = sys.platform == "darwin" and platform.machine() == "arm64"


def _is_macos_arm64_witness(nodeid: str) -> bool:
    return any(
        nodeid == entry or nodeid.startswith((entry + "[", entry + "::"))
        for entry in _MACOS_ARM64_WITNESSES
    )


def pytest_configure(config: pytest.Config) -> None:
    # Suppress ConvergenceWarning suite-wide. pytest resolves this filter's
    # category per test, after pytest-cov has started; in pyproject's
    # ``filterwarnings`` it would import mltpy unmeasured (#307).
    config.addinivalue_line("filterwarnings", "ignore::mltpy.ConvergenceWarning")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if _ON_MACOS_ARM64:
        return
    skip = pytest.mark.skip(reason="bit-exact witness recorded on macOS arm64")
    for item in items:
        if _is_macos_arm64_witness(item.nodeid):
            item.add_marker(skip)


def _fail_optimize(*args: object, **kwargs: object) -> None:
    raise AssertionError("optimize() must not run in this test")


@pytest.fixture
def no_optimize(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if ``fit()`` reaches the optimiser."""
    monkeypatch.setattr("mltpy.model.optimize", _fail_optimize)


@pytest.fixture
def script_solvers() -> Iterator[Callable[..., None]]:
    """``script_solvers(minimize=..., auglag=...)``: replace a fit's solvers.

    Every fit after the call, to the end of the test, calls the given ones
    (``mltpy._attempt.Solvers``, #329). A solver a call does not name is the
    real one, also where an earlier call replaced it: pass both together. A
    test that also fits with the real solvers afterwards, or before, opens
    ``using_solvers`` around the scripted fit instead.
    """
    # Not at the top: that would import mltpy before pytest-cov starts (#307).
    from mltpy._attempt import REAL_SOLVERS, using_solvers

    with ExitStack() as stack:

        def script(**solvers: Callable[..., Any]) -> None:
            stack.enter_context(using_solvers(replace(REAL_SOLVERS, **solvers)))

        yield script


@pytest.fixture(scope="session")
def survreg_residual_ref() -> dict[str, np.ndarray]:
    """R's shift-path ``Survreg`` residual and trafo reference (#291)."""
    return _survreg_residual_ref.load_ref()
