"""One fit's constraint rows and pins: ``_rows.FitRows`` (issue #296).

``FitRows`` is the single source of the rows the gate judges and the rows each
solver solves. ``.matrices`` is the Reduced row set (``GLOSSARY.md``):
``A_ineq = [D; support]``, ``C_eq = [boundary; pins]``. SciPy removes the pin
rows' coefficients from its free vector instead, so ``.scipy(solver)`` holds
exactly the rows of ``.matrices`` that are not pin rows.

A boundary row (``lower`` / ``upper``) whose coefficient a pin row already
fixes is dropped, on every solver path: before #296 auglag kept both, so its
``C_eq`` held the row e_0 twice when ``lower=-3`` and ``fixed_params={0: -3}``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _fit_rows import scipy_rows as _scipy_rows

import mltpy._rows as rows_module
from mltpy._rows import FitRows
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.constraints import (
    _difference_matrix,
    build_constraint_matrices_interaction,
)
from mltpy.optimizer import OptimizerConfig, _optimize

SOLVERS = ("auglag", "slsqp", "trust-constr")
ORDER = 4
N_PARAMS = ORDER + 1

# (bound, pin): a boundary pin and a fixed_params entry on the same coefficient.
BOUND_AND_PIN: dict[str, dict[str, Any]] = {
    "lower": {"lower": -3.0, "fixed_params": {0: -3.0}},
    "upper": {"upper": 3.0, "fixed_params": {ORDER: 3.0}},
}
PIN_ONLY: dict[str, dict[str, Any]] = {
    "lower": {"fixed_params": {0: -3.0}},
    "upper": {"fixed_params": {ORDER: 3.0}},
}


def _shift_rows(
    pins: dict[str, Any], *, exponential: bool = False, q: int = 1
) -> FitRows:
    X = np.linspace(0.5, 2.0, 7)[:, None] * np.ones((1, q))
    return FitRows.shift(
        fixed_params=pins.get("fixed_params"),
        lower=pins.get("lower"),
        upper=pins.get("upper"),
        n_params=N_PARAMS,
        total_params=N_PARAMS + q,
        nonneg_lower=exponential,
        X=X,
        offset=None,
        scaling=None,
    )


class TestShiftBoundAndPin:
    """A bound and a pin on one coefficient give one equality row."""

    @pytest.mark.parametrize("exponential", [False, True])
    @pytest.mark.parametrize("case", sorted(BOUND_AND_PIN))
    def test_c_eq_has_no_duplicate_row(self, case, exponential):
        rows = _shift_rows(BOUND_AND_PIN[case], exponential=exponential)
        C = rows.matrices.C_eq
        assert C.shape[0] == 1
        assert np.unique(C, axis=0).shape[0] == C.shape[0]
        index = 0 if case == "lower" else ORDER
        np.testing.assert_array_equal(C[0], np.eye(N_PARAMS + 1)[index])

    @pytest.mark.parametrize("exponential", [False, True])
    @pytest.mark.parametrize("case", sorted(BOUND_AND_PIN))
    def test_matches_pin_only_rows(self, case, exponential):
        both = _shift_rows(BOUND_AND_PIN[case], exponential=exponential).matrices
        pin = _shift_rows(PIN_ONLY[case], exponential=exponential).matrices
        for name in ("A_ineq", "b_ineq", "C_eq", "d_eq"):
            np.testing.assert_array_equal(getattr(both, name), getattr(pin, name))

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    @pytest.mark.parametrize("exponential", [False, True])
    @pytest.mark.parametrize(
        "pins",
        [*BOUND_AND_PIN.values(), {"lower": -3.0}, {"lower": -3.0, "upper": 3.0}],
        ids=["lower-pin", "upper-pin", "lower", "lower-upper"],
    )
    def test_scipy_holds_the_non_pin_rows_of_matrices(self, pins, exponential, solver):
        rows = _shift_rows(pins, exponential=exponential)
        cm = rows.matrices
        A, b, C, d = _scipy_rows(rows.scipy(solver), rows.total_params)
        n_pin = len(rows.pin_rows)
        np.testing.assert_array_equal(A, cm.A_ineq)
        np.testing.assert_array_equal(b, cm.b_ineq)
        np.testing.assert_array_equal(C, cm.C_eq[: cm.C_eq.shape[0] - n_pin])
        np.testing.assert_array_equal(d, cm.d_eq[: cm.d_eq.shape[0] - n_pin])
        # The pin rows are exactly the coefficients SciPy removes.
        split = rows.scipy_split
        if n_pin:
            assert split is not None
            np.testing.assert_array_equal(
                cm.C_eq[cm.C_eq.shape[0] - n_pin :],
                np.eye(rows.total_params)[list(rows.pin_rows)],
            )
            assert sorted(rows.pin_rows) == split[1].tolist()
        else:
            assert split is None


class TestShiftViews:
    def test_without_pins_holds_monotonicity_then_support(self):
        rows = _shift_rows({}, exponential=True, q=2)
        X = np.linspace(0.5, 2.0, 7)[:, None] * np.ones((1, 2))
        support = np.zeros((7, N_PARAMS + 2))
        support[:, 0] = 1.0
        support[:, N_PARAMS:] = X
        cm = rows.matrices
        np.testing.assert_array_equal(
            cm.A_ineq, np.vstack([_difference_matrix(N_PARAMS, N_PARAMS + 2), support])
        )
        np.testing.assert_array_equal(cm.b_ineq, np.zeros(ORDER + 7))
        assert cm.C_eq.shape == (0, N_PARAMS + 2) and cm.d_eq.shape == (0,)
        assert cm.nonlinear_ineq is None
        assert rows.pins == {} and rows.pin_rows == {} and rows.forced == {}
        assert rows.range_rows is None and rows.scipy_split is None
        np.testing.assert_array_equal(rows.mono_rows, np.arange(ORDER))

    @pytest.mark.parametrize(
        "design",
        [
            dict(X=np.array([[1.0], [-2.0]]), offset=np.array([0.5, 0.0])),
            dict(
                X=np.array([[1.0], [-1.0]]),
                offset=np.full(2, 0.2),
                scaling=np.array([[0.5], [-1.0]]),
            ),
        ],
        ids=["linear", "scaled"],
    )
    def test_range_rows_are_the_models(self, design):
        """A pinned fit's range rows are those ``_range_rows`` gives the
        model for its profile bounds (ADR 0010, Decisions 10–12)."""
        scaling = design.get("scaling")
        q_s = 0 if scaling is None else scaling.shape[1]
        total = 3 + 1 + q_s
        rows = FitRows.shift(
            fixed_params={2: 1.0},
            lower=None,
            upper=None,
            n_params=3,
            total_params=total,
            nonneg_lower=True,
            X=design["X"],
            offset=design["offset"],
            scaling=scaling,
        )
        model = rows_module._range_rows(
            3,
            total,
            nonneg_lower=True,
            X=design["X"],
            offset=design["offset"],
            q_s=q_s,
            X_scale=scaling,
        )
        if scaling is None:
            assert isinstance(rows.range_rows, tuple) and isinstance(model, tuple)
            for ours, theirs in zip(rows.range_rows, model, strict=True):
                np.testing.assert_array_equal(ours, theirs)
        else:
            assert isinstance(rows.range_rows, rows_module._ScaledRows)
            assert isinstance(model, rows_module._ScaledRows)
            for ours, theirs in zip(
                rows.range_rows.monotone, model.monotone, strict=True
            ):
                np.testing.assert_array_equal(ours, theirs)
            for name in ("X", "X_scale", "offset"):
                np.testing.assert_array_equal(
                    getattr(rows.range_rows.support, name),
                    getattr(model.support, name),
                )

    def test_squeezed_pins_are_pin_rows_and_drop_their_rows(self):
        rows = _shift_rows({"fixed_params": {3: 1.0, 1: 1.0}})
        assert rows.pin_rows == {1: 1.0, 2: 1.0, 3: 1.0}
        assert rows.pins == {1: 1.0, 2: 1.0, 3: 1.0}
        # D rows 1 (θ2 − θ1) and 2 (θ3 − θ2) touch only fixed coefficients.
        np.testing.assert_array_equal(rows.mono_rows, [0, 3])
        assert rows.matrices.A_ineq.shape[0] == 2
        np.testing.assert_array_equal(rows.matrices.d_eq, [1.0, 1.0, 1.0])

    def test_user_pin_order_is_kept_without_squeeze(self):
        rows = _shift_rows({"fixed_params": {3: 2.0, 1: 1.0}})
        assert list(rows.pin_rows) == [3, 1]
        np.testing.assert_array_equal(rows.matrices.d_eq, [2.0, 1.0])

    def test_forced_coefficient_is_a_pin_row(self):
        # Exponential, no covariates: θ0 ≥ 0 and θ1 = 0 force θ0 = 0.
        rows = FitRows.shift(
            fixed_params={1: 0.0},
            lower=None,
            upper=None,
            n_params=3,
            total_params=3,
            nonneg_lower=True,
            X=None,
            offset=None,
            scaling=None,
        )
        assert rows.forced == {0: 0.0}
        assert rows.pin_rows == {0: 0.0, 1: 0.0}
        assert rows.range_rows is not None
        np.testing.assert_array_equal(rows.matrices.C_eq, np.eye(3)[[0, 1]])


class TestInteraction:
    @pytest.mark.parametrize("exponential", [False, True])
    def test_wraps_the_interaction_matrices(self, exponential):
        basis = InteractionBasis(
            BernsteinBasis(order=3, support=(0.0, 1.0)), OneHotBasis(K=2)
        )
        X = np.array([0, 1, 1, 0])
        rows = FitRows.interaction(
            basis, q_s=0, nonneg_lower=exponential, X=X, offset=None
        )
        cm = build_constraint_matrices_interaction(
            basis, nonneg_lower=exponential, X=X if exponential else None
        )
        for name in ("A_ineq", "b_ineq", "C_eq", "d_eq"):
            np.testing.assert_array_equal(
                getattr(rows.matrices, name), getattr(cm, name)
            )
        assert rows.pins == {} and rows.pin_rows == {} and rows.scipy_split is None
        for solver in ("slsqp", "trust-constr"):
            A, b, C, _ = _scipy_rows(rows.scipy(solver), rows.total_params)
            np.testing.assert_array_equal(A, cm.A_ineq)
            np.testing.assert_array_equal(b, cm.b_ineq)
            assert C.shape[0] == 0


@pytest.fixture(scope="module")
def normal_data() -> np.ndarray:
    return np.random.default_rng(296).normal(size=60)


@pytest.mark.parametrize("case", sorted(BOUND_AND_PIN))
@pytest.mark.parametrize("solver", SOLVERS)
def test_bound_and_pin_fit_equals_pin_only_fit(normal_data, solver, case):
    """A bound on a pinned coefficient changes nothing the solvers see.

    Both fits start from one point that holds both pins: ``lower`` and
    ``upper`` also move the default linear start (``_initial_theta``), which
    alone moves SciPy's θ̂ by up to 4e-6 here. From one start, every solver
    sees the same rows, so SciPy's θ̂ agree bit for bit. Before #296 auglag's
    rows held the boundary row and the pin row both.
    """
    basis = BernsteinBasis(order=ORDER, support=(-4.0, 4.0))
    start = np.linspace(-3.0, 3.0, N_PARAMS)

    def fit(pins: dict[str, Any]) -> Any:
        config = OptimizerConfig(solver=solver, random_state=0, **pins)
        return _optimize(basis, normal_data, config=config, theta_start=start)

    both, pin = fit(BOUND_AND_PIN[case]), fit(PIN_ONLY[case])
    assert both.verification["verdict"] == "verified"
    assert pin.verification["verdict"] == "verified"
    if solver == "auglag":
        np.testing.assert_allclose(both.theta, pin.theta, rtol=1e-6, atol=1e-10)
        for result in (both, pin):
            assert result.constraint_C_eq is not None
            assert result.constraint_C_eq.shape[0] == 1
            assert result.lambda_eq is not None and result.lambda_eq.shape == (1,)
    else:
        np.testing.assert_array_equal(both.theta, pin.theta)


# ---------------------------------------------------------------------------
# Pins and feasible ranges (ADR 0010), the source of FitRows.pins
# ---------------------------------------------------------------------------
# The unit tests of the fit's pins, _feasible_ranges and the range rows,
# moved here from test_fixed_coefficients.py (#299), whose fits use them.


def _config_pins(
    config: OptimizerConfig,
    n_params: int,
    *,
    total_params: int | None = None,
    exponential: bool = False,
    X: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    X_scale: np.ndarray | None = None,
) -> dict[int, float]:
    """``FitRows.pins`` of a fit with the pins of ``config``.

    ``exponential`` adds the support rows on ``X``, ``offset`` and
    ``X_scale``, so the range LPs can force coefficients (ADR 0010).
    """
    q_d = 0 if X is None else X.shape[1]
    q_s = 0 if X_scale is None else X_scale.shape[1]
    return FitRows.shift(
        fixed_params=config.fixed_params,
        lower=config.lower,
        upper=config.upper,
        n_params=n_params,
        total_params=n_params + q_d + q_s if total_params is None else total_params,
        nonneg_lower=exponential,
        X=X,
        offset=offset,
        scaling=X_scale,
    ).pins


class TestSqueezedPins:
    """``FitRows.pins``: the user's pins plus the squeeze (Decision 9)."""

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({}, {}),
            ({"fixed_params": {2: 1.0, 4: 1.0}}, {2: 1.0, 3: 1.0, 4: 1.0}),
            ({"fixed_params": {1: 1.0, 4: 1.0}}, {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}),
            ({"lower": 1.0, "fixed_params": {2: 1.0}}, {0: 1.0, 1: 1.0, 2: 1.0}),
            ({"fixed_params": {2: 1.0}, "upper": 1.0}, {2: 1.0, 3: 1.0, 4: 1.0}),
            ({"lower": 1.0, "upper": 1.0}, dict.fromkeys(range(5), 1.0)),
            # Adjacent equal pins squeeze nothing; that row is Decision 7's.
            ({"fixed_params": {2: 1.0, 3: 1.0}}, {2: 1.0, 3: 1.0}),
            # Unequal pins leave the coefficient between them free.
            ({"fixed_params": {1: 0.0, 3: 1.0}}, {1: 0.0, 3: 1.0}),
            # Two separate segments.
            (
                {"lower": 0.0, "fixed_params": {2: 0.0, 3: 1.0}, "upper": 1.0},
                {0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0, 4: 1.0},
            ),
            # Only consecutive pins squeeze: θ1 = 0 < θ3 = 1 frees θ2.
            (
                {"fixed_params": {0: 0.0, 1: 0.0, 3: 1.0}},
                {0: 0.0, 1: 0.0, 3: 1.0},
            ),
            # Shift coefficients are outside the monotone block.
            ({"fixed_params": {4: 1.0, 6: 1.0}}, {4: 1.0, 6: 1.0}),
        ],
    )
    def test_squeeze(self, config, expected):
        pins = _config_pins(OptimizerConfig(**config), 5, total_params=7)
        assert pins == expected
        assert all(isinstance(v, float) for v in pins.values())

    def test_user_config_is_not_modified(self):
        config = OptimizerConfig(fixed_params={2: 1.0, 4: 1.0})
        _config_pins(config, 5)
        assert config.fixed_params == {2: 1.0, 4: 1.0}


# ---------------------------------------------------------------------------
# Linear range rows and forced pins (#262, ADR 0010 Decision 10)
# ---------------------------------------------------------------------------


def _rows(
    n_params: int,
    *,
    X: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    q_s: int = 0,
    X_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    total = n_params + (0 if X is None else X.shape[1]) + q_s
    rows = rows_module._range_rows(
        n_params,
        total,
        nonneg_lower=True,
        X=X,
        offset=offset,
        q_s=q_s,
        X_scale=X_scale,
    )
    assert isinstance(rows, tuple)
    return rows


class TestLinearSupportRows:
    def test_monotonicity_then_support_rows(self):
        X = np.array([[1.0], [-2.0]])
        A, b = _rows(3, X=X, offset=np.array([0.5, 0.0]))
        np.testing.assert_array_equal(
            A,
            [
                [-1.0, 1.0, 0.0, 0.0],
                [0.0, -1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, -2.0],
            ],
        )
        np.testing.assert_array_equal(b, [0.0, 0.0, -0.5, 0.0])

    @pytest.mark.parametrize(
        "kwargs",
        [
            # Not exponential: no support rows.
            dict(nonneg_lower=False, X=None, offset=None, q_s=0, X_scale=None),
            # Scaled with a shift block: the nonlinear block (ADR 0005).
            dict(
                nonneg_lower=True,
                X=np.array([[1.0]]),
                offset=None,
                q_s=1,
                X_scale=np.array([[0.5]]),
            ),
        ],
    )
    def test_not_linear_without_linear_support_rows(self, kwargs):
        total = 3 + (0 if kwargs["X"] is None else 1) + kwargs["q_s"]
        rows = rows_module._range_rows(3, total, **kwargs)
        assert not isinstance(rows, tuple)

    def test_scaled_without_shift_and_offset_is_linear(self):
        """The collapse θ_b[0] ≥ 0 (ADR 0005 Decision 2): γ has a zero column."""
        A, _ = _rows(3, q_s=1, X_scale=np.ones((2, 1)))
        np.testing.assert_array_equal(A[-1], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(A[:, 3], 0.0)


class TestFeasibleRanges:
    def test_unconditional_floor(self):
        """θ0 ≥ 0 and monotonicity: every basis coefficient lies in [0, ∞)."""
        ranges = rows_module._feasible_ranges({}, _rows(4), [0, 1, 2, 3])
        assert ranges == dict.fromkeys(range(4), (0.0, np.inf))

    def test_pins_bound_from_both_sides(self):
        ranges = rows_module._feasible_ranges({2: 1.5}, _rows(4), [0, 1, 3])
        assert ranges == {0: (0.0, 1.5), 1: (0.0, 1.5), 3: (1.5, np.inf)}

    def test_offset_moves_the_floor(self):
        rows = _rows(3, offset=np.array([-0.25, 0.5]))
        assert rows_module._feasible_ranges({}, rows, [0]) == {0: (0.25, np.inf)}

    def test_shift_coefficient(self):
        """θ0 ≤ θ1 = 1 and θ0 + 2β ≥ 0, θ0 − β ≥ 0 give β ∈ [−1/2, 1]."""
        rows = _rows(2, X=np.array([[2.0], [-1.0]]))
        lo, hi = rows_module._feasible_ranges({1: 1.0}, rows, [2])[2]
        np.testing.assert_allclose([lo, hi], [-0.5, 1.0], rtol=1e-12)

    def test_untouched_coefficient_is_unbounded(self):
        """A zero covariate column (and γ) appears in no row."""
        rows = _rows(2, X=np.array([[0.0], [0.0]]))
        assert rows_module._feasible_ranges({}, rows, [2]) == {2: (-np.inf, np.inf)}

    @pytest.mark.parametrize(
        "pins",
        [
            {1: -1.0},  # θ0 ≥ 0 and θ0 ≤ −1: an infeasible LP.
            {0: -1.0},  # A violated constant row (ConstantRowError later).
        ],
    )
    def test_infeasible_pins_give_unknown_ranges(self, pins):
        free = [j for j in range(3) if j not in pins]
        ranges = rows_module._feasible_ranges(pins, _rows(3), free)
        assert ranges == dict.fromkeys(free, (-np.inf, np.inf))

    def test_empty_request(self):
        assert rows_module._feasible_ranges({}, _rows(3), []) == {}


class TestForcedPins:
    """``FitRows.pins`` with linear support rows adds the forced coefficients."""

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({}, {}),
            ({"fixed_params": {1: 0.0}}, {0: 0.0, 1: 0.0}),
            ({"fixed_params": {2: 0.0}}, {0: 0.0, 1: 0.0, 2: 0.0}),
            ({"upper": 0.0}, dict.fromkeys(range(4), 0.0)),
            # A positive pin leaves θ0 the range [0, 1].
            ({"fixed_params": {1: 1.0}}, {1: 1.0}),
            # Within 1e-8·max(1, |c|) of the floor: forced onto c exactly.
            ({"fixed_params": {1: 5e-9}}, {0: 5e-9, 1: 5e-9}),
            ({"fixed_params": {1: 2e-8}}, {1: 2e-8}),
            # θ0 pinned: nothing above it is bounded.
            ({"lower": 0.0}, {0: 0.0}),
        ],
    )
    def test_unconditional(self, config, expected):
        pins = _config_pins(OptimizerConfig(**config), 4, exponential=True)
        assert pins == expected
        assert all(isinstance(v, float) for v in pins.values())

    def test_without_rows_nothing_is_forced(self):
        config = OptimizerConfig(fixed_params={1: 0.0})
        assert _config_pins(config, 4) == {1: 0.0}

    def test_beta_of_both_signs_is_forced_to_zero(self):
        X = np.array([[1.5], [-0.5], [2.0]])
        pins = _config_pins(OptimizerConfig(lower=0.0), 3, exponential=True, X=X)
        assert pins == {0: 0.0, 3: 0.0}

    def test_beta_takes_the_lp_midpoint(self):
        """θ0 = 0 with θ0 + β ≥ 1 and θ0 − β ≥ −1: β = 1, which is no pin
        value."""
        design = dict(X=np.array([[1.0], [-1.0]]), offset=np.array([-1.0, 1.0]))
        pins = _config_pins(OptimizerConfig(lower=0.0), 3, exponential=True, **design)
        assert pins.keys() == {0, 3}
        np.testing.assert_allclose(pins[3], 1.0, rtol=0, atol=1e-12)

    def test_beta_of_one_sign_is_not_forced(self):
        X = np.array([[1.0], [2.0]])
        pins = _config_pins(OptimizerConfig(lower=0.0), 3, exponential=True, X=X)
        assert pins == {0: 0.0}

    def test_gamma_is_never_forced(self):
        config = OptimizerConfig(fixed_params={1: 0.0})
        pins = _config_pins(config, 4, exponential=True, X_scale=np.ones((3, 1)))
        assert pins == {0: 0.0, 1: 0.0}

    def test_squeezed_coefficients_are_kept(self):
        config = OptimizerConfig(fixed_params={1: 1.0, 3: 1.0})
        assert _config_pins(config, 5, exponential=True) == {
            1: 1.0,
            2: 1.0,
            3: 1.0,
        }

    def test_no_lp_without_a_pin(self, monkeypatch):
        def fail(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the LP ran without a pin")

        monkeypatch.setattr(rows_module, "linprog", fail)
        assert _config_pins(OptimizerConfig(), 4, exponential=True) == {}
        # FitRows asks only with a pin; the rule itself runs no LP without one.
        assert rows_module._forced_coefficients({}, _rows(4), 4) == {}


# ---------------------------------------------------------------------------
# Scaled support rows (#272, ADR 0010 Decision 12)
# ---------------------------------------------------------------------------
# The scaled rows θ0·fᵢ + x_d,i·β ≥ −offsetᵢ, fᵢ = exp(0.5·x_s,i·γ), are
# nonlinear. For θ0 ≤ 0, e^u ≥ 1 + u gives the relaxed linear rows
# κᵢθ0 + 0.5κᵢx_s,i,R·δ + x_d,i·β ≥ −offsetᵢ, θ0 ≤ 0, with δ = θ0·γ_R free,
# whose ranges enclose the true ones. With every γ fixed the rows are exactly
# linear (Decision 10 as written).

# The hull design: 0 lies in the interior of the convex hull of the rows
# (x_d,i, x_s,i), so the relaxed floor is exactly −offset.
_HULL_X = np.array([[1.0], [-1.0], [0.0], [0.0]])
_HULL_XS = np.array([[0.0], [0.0], [1.0], [-1.0]])
# The hull fit's design, for _config_pins.
_HULL: dict[str, Any] = dict(
    exponential=True, X=_HULL_X, X_scale=_HULL_XS, offset=np.full(4, 0.2)
)


def _scaled_rows(
    n_params: int,
    X: np.ndarray | None,
    X_scale: np.ndarray,
    offset: np.ndarray,
) -> Any:
    total = n_params + (0 if X is None else X.shape[1]) + X_scale.shape[1]
    rows = rows_module._range_rows(
        n_params,
        total,
        nonneg_lower=True,
        X=X,
        offset=offset,
        q_s=X_scale.shape[1],
        X_scale=X_scale,
    )
    assert isinstance(rows, rows_module._ScaledRows)
    return rows


def _hull_rows(offset: float = 0.2) -> Any:
    return _scaled_rows(3, _HULL_X, _HULL_XS, np.full(4, offset))


def _true_floor(X: np.ndarray, X_scale: np.ndarray, offset: np.ndarray) -> float:
    """min θ0 over the exact scaled rows, for a floor below 0 (test-only).

    For θ0 = −t < 0 the rows read ``t·exp(0.5·x_s,i·γ) ≤ offsetᵢ + x_d,i·β``,
    i.e. ``log t + 0.5·x_s,i·γ − log(offsetᵢ + x_d,i·β) ≤ 0``: a convex
    programme in (log t, β, γ). Its maximum s* gives the floor ``−exp(s*)``.

    SLSQP's point is accepted only with a KKT certificate, which proves
    global optimality for a convex programme: on the rows active to 1e-7,
    multipliers λ ≥ 0 (NNLS) with Σλᵢ = 1, Σλᵢ·x_d,i/(offsetᵢ + x_d,i·β) = 0
    and Σλᵢ·x_s,i = 0, to 1e-8.
    """
    from scipy.optimize import minimize, nnls

    q_d = X.shape[1]

    def rows(z: np.ndarray) -> np.ndarray:
        s, beta, gamma = z[0], z[1 : 1 + q_d], z[1 + q_d :]
        arg = offset + X @ beta
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(arg) - 0.5 * (X_scale @ gamma) - s

    def jac(z: np.ndarray) -> np.ndarray:
        arg = offset + X @ z[1 : 1 + q_d]
        return np.column_stack(
            [-np.ones(len(offset)), X / arg[:, None], -0.5 * X_scale]
        )

    z0 = np.zeros(1 + q_d + X_scale.shape[1])
    z0[0] = float(np.log(offset.min())) - 1.0
    res = minimize(
        lambda z: -z[0],
        z0,
        jac=lambda z: -np.eye(z.size)[0],
        constraints=[{"type": "ineq", "fun": rows, "jac": jac}],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 2000},
    )
    values = rows(res.x)
    assert np.all(values >= -1e-10)
    active = values <= 1e-7
    # KKT of max s: e_s = Σ λᵢ·(−∇cᵢ), i.e. M λ = e_s with M's columns
    # (1, x_d,i/argᵢ, 0.5·x_s,i).
    M = -jac(res.x)[active].T
    target = np.zeros(M.shape[0])
    target[0] = 1.0
    _, residual = nnls(M, target)
    assert residual <= 1e-8, (res.message, residual)
    return -float(np.exp(res.x[0]))


class TestRangeRows:
    def test_scaled_block_gives_scaled_rows(self):
        rows = _hull_rows()
        np.testing.assert_array_equal(rows.support.X, _HULL_X)
        np.testing.assert_array_equal(rows.support.X_scale, _HULL_XS)
        np.testing.assert_array_equal(rows.support.offset, np.full(4, 0.2))
        A, b = rows.monotone
        np.testing.assert_array_equal(
            A, [[-1.0, 1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0, 0.0]]
        )
        np.testing.assert_array_equal(b, [0.0, 0.0])

    def test_none_without_support_rows(self):
        rows = rows_module._range_rows(
            3, 3, nonneg_lower=False, X=None, offset=None, q_s=0, X_scale=None
        )
        assert rows is None


class TestScaledFeasibleRanges:
    def test_relaxed_floor_is_exact_on_the_hull(self):
        """No pins: every basis coefficient lies in [−0.2, ∞); β and γ are
        unknown, because θ0 can be positive."""
        ranges = rows_module._feasible_ranges({}, _hull_rows(), list(range(5)))
        for j in range(3):
            assert ranges[j][1] == np.inf
            np.testing.assert_allclose(ranges[j][0], -0.2, rtol=0, atol=1e-15)
        assert ranges[3] == ranges[4] == (-np.inf, np.inf)

    def test_theta0_on_the_floor_forces_beta_and_gamma(self):
        ranges = rows_module._feasible_ranges({0: -0.2}, _hull_rows(), [1, 2, 3, 4])
        np.testing.assert_allclose(ranges[1][0], -0.2, rtol=0, atol=1e-15)
        assert ranges[1][1] == np.inf
        for j in (3, 4):
            np.testing.assert_allclose(ranges[j], [0.0, 0.0], rtol=0, atol=1e-15)

    def test_theta0_below_zero_bounds_gamma_through_delta(self):
        """θ0 = a = −0.1 above the floor −0.2: the rows ±β ≥ −0.1 and
        ±δ/2 ≥ −0.1 give β ∈ [−0.1, 0.1], δ ∈ [−0.2, 0.2] and
        γ = δ/a ∈ [−2, 2]."""
        ranges = rows_module._feasible_ranges({0: -0.1}, _hull_rows(), [3, 4])
        np.testing.assert_allclose(ranges[3], [-0.1, 0.1], rtol=1e-12)
        np.testing.assert_allclose(ranges[4], [-2.0, 2.0], rtol=1e-12)

    @pytest.mark.parametrize("a", [0.0, 0.3])
    def test_gamma_is_unknown_unless_theta0_is_fixed_below_zero(self, a):
        """At a = 0 the rows do not involve γ; above 0 the relaxation does
        not apply, so β is unknown too."""
        ranges = rows_module._feasible_ranges({0: a}, _hull_rows(), [1, 3, 4])
        assert ranges[4] == (-np.inf, np.inf)
        assert ranges[1] == (a, np.inf)
        if a > 0.0:
            assert ranges[3] == (-np.inf, np.inf)

    def test_positive_floor_ends_at_zero(self):
        """offset ≡ −0.2: the relaxed rows have no point with θ0 ≤ 0, so the
        end is L₊ = 0, valid but slack (the true floor is 0.2)."""
        rows = _scaled_rows(3, None, np.array([[1.0], [-1.0]]), np.full(2, -0.2))
        ranges = rows_module._feasible_ranges({}, rows, [0, 1, 2])
        assert ranges == dict.fromkeys(range(3), (0.0, np.inf))

    def test_upper_ends_come_from_monotonicity_and_pins(self):
        ranges = rows_module._feasible_ranges({2: 1.5}, _hull_rows(), [0, 1])
        for j in (0, 1):
            np.testing.assert_allclose(ranges[j], [-0.2, 1.5], rtol=0, atol=1e-15)

    @pytest.mark.parametrize("g", [2.0 * np.log(2.0), -1.3])
    def test_every_gamma_fixed_gives_the_exact_floor(self, g):
        """A5 of #272: with γ fixed at g and x_d = x_s = ±1 the rows are
        κ±·θ0 ± β ≥ −0.2, κ± = exp(±g/2); their sum gives the exact floor
        −0.4/(κ₊ + κ₋) = −0.2/cosh(g/2)."""
        s = np.array([[1.0], [-1.0]])
        rows = _scaled_rows(3, s, s, np.full(2, 0.2))
        lo, hi = rows_module._feasible_ranges({4: g}, rows, [0])[0]
        np.testing.assert_allclose(lo, -0.2 / np.cosh(g / 2.0), rtol=1e-12)
        assert hi == np.inf

    @pytest.mark.parametrize("pins", [{1: -1.0}, {0: -1.0}])
    def test_infeasible_pins_give_unknown_lower_ends(self, pins):
        """Below the floor −0.2 no point is feasible: every lower end, and
        β's and γ's ranges, are unknown. Basis upper ends still come from
        monotonicity and the pins."""
        free = [j for j in range(5) if j not in pins]
        ranges = rows_module._feasible_ranges(pins, _hull_rows(), free)
        for j in free:
            assert ranges[j][0] == -np.inf
            if j >= 3:
                assert ranges[j][1] == np.inf


class TestScaledForcedPins:
    def test_theta0_pin_on_the_floor_forces_beta_and_gamma(self):
        config = OptimizerConfig(fixed_params={0: -0.2})
        pins = _config_pins(config, 3, **_HULL)
        assert pins == {0: -0.2, 3: 0.0, 4: 0.0}
        assert all(isinstance(v, float) for v in pins.values())
        assert not np.signbit(pins[4])  # d/a with d = 0 is +0.0

    def test_forced_theta0_runs_a_second_pass(self):
        """θ1 pinned at −0.2 forces θ0 = −0.2 against the relaxed floor; only
        with θ0 pinned does γ get a range, so a second LP pass forces it."""
        config = OptimizerConfig(fixed_params={1: -0.2})
        pins = _config_pins(config, 3, **_HULL)
        assert pins == {0: -0.2, 1: -0.2, 3: 0.0, 4: 0.0}

    def test_beta_forced_off_zero_with_gamma_fixed(self):
        """A5 of #272: γ fixed at 2·ln 2 and θ0 pinned on the exact floor
        −0.16 force β = 0.2·tanh(ln 2) = 0.12, the LP midpoint."""
        s = np.array([[1.0], [-1.0]])
        g = 2.0 * np.log(2.0)
        config = OptimizerConfig(fixed_params={0: -0.2 / np.cosh(g / 2.0), 4: g})
        pins = _config_pins(
            config, 3, exponential=True, X=s, X_scale=s, offset=np.full(2, 0.2)
        )
        assert pins.keys() == {0, 3, 4}
        np.testing.assert_allclose(pins[3], 0.2 * np.tanh(g / 2.0), rtol=1e-9)

    def test_theta0_above_the_floor_forces_nothing(self):
        config = OptimizerConfig(fixed_params={0: -0.1})
        pins = _config_pins(config, 3, **_HULL)
        assert pins == {0: -0.1}

    def test_no_lp_without_a_pin(self, monkeypatch):
        def fail(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the LP ran without a pin")

        monkeypatch.setattr(rows_module, "linprog", fail)
        assert _config_pins(OptimizerConfig(), 3, **_HULL) == {}


@pytest.mark.parametrize("seed", range(12))
def test_relaxed_floor_is_below_the_true_floor(seed):
    """A6 of #272: on random designs the relaxed floor is at most the
    convex-programme floor, and at most θ0 at every sampled feasible point."""
    rng = np.random.default_rng(27200 + seed)
    n = 25
    X = rng.normal(size=(n, int(rng.integers(1, 3))))
    X_scale = rng.normal(size=(n, int(rng.integers(1, 3))))
    offset = 0.2 * np.exp(rng.normal(scale=0.5, size=n))
    rows = _scaled_rows(4, X, X_scale, offset)
    relaxed = rows_module._feasible_ranges({}, rows, [0])[0][0]
    assert relaxed <= _true_floor(X, X_scale, offset) + 1e-9
    for _ in range(200):
        beta = rng.normal(scale=0.3, size=X.shape[1])
        gamma = rng.normal(scale=1.0, size=X_scale.shape[1])
        f = np.exp(0.5 * (X_scale @ gamma))
        # The smallest feasible θ0 at (β, γ), whatever its sign.
        theta0 = float(np.max((-offset - X @ beta) / f))
        assert relaxed <= theta0 + 1e-12
