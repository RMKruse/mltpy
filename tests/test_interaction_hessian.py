"""Closed-form observed information on the InteractionBasis exact-data path (#118).

For observation ``i`` with design rows ``A_i = a(y_i) ⊗ b(x_i)`` and
``D_i = a'(y_i) ⊗ b(x_i)``, ``t = vec_C(Θ)``, ``g = A·t``, ``g' = D·t``,
``f = exp(0.5·x_s·γ)`` (``f = 1`` unscaled) and ``h = g·f + offset``, the
negative log-likelihood is ``-log f_Z(h) - log g' - 0.5·x_s·γ``. With
``ψ = d log f_Z/dh``, ``c = -ψ'(h)`` and ``r = -ψ(h)``, each positive-weight row
adds ``w_i`` times::

    H_tt = c f² A Aᵀ + D Dᵀ / g'²
    H_tγ = 0.5 f (c g f + r) A x_sᵀ
    H_γγ = 0.25 g f (c g f + r) x_s x_sᵀ

the shift path's ``h_0·f`` blocks with the design in place of ``B`` and no
``β`` (ADR 0003, #127 amendment). The references are the independent oracle
(``tests/_likelihood_oracle.py``), R's analytic ``Hessian()`` and ``vcov()``
for unscaled fits, the shift path through an intercept x-basis, and the
finite-difference Hessian.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, replace
from typing import Literal

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

import mltpy.likelihood as likelihood_module
import mltpy.optimizer as optimizer_module
from mltpy import (
    ConditionalTransformationModel,
    InteractionBasis,
    InterceptBasis,
    LogBernsteinBasis,
    OptimizerConfig,
    hessian,
)
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import (
    BaseDistribution,
    InfeasibleParameterError,
    _get_dist,
    _hessian_interaction_fd,
    _InteractionDesign,
)

type Arr = NDArray[np.float64]
type SolverName = Literal["auglag", "trust-constr"]

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"

Y_SUPPORT = (0.5, 3.5)
X_SUPPORT = (0.0, 1.0)
Y_ORDER, X_ORDER = 3, 2
P, Q = Y_ORDER + 1, X_ORDER + 1
PQ = P * Q  # length of vec_C(Θ)


@dataclass(frozen=True)
class _Case:
    """Exact interaction rows and a point ``θ = [vec_C(Θ) | γ]``."""

    y: Arr
    x: Arr
    x_s: Arr | None
    offset: Arr
    weights: Arr
    theta: Arr


def _basis() -> InteractionBasis:
    return InteractionBasis(
        y_basis=BernsteinBasis(order=Y_ORDER, support=Y_SUPPORT),
        x_basis=BernsteinBasis(order=X_ORDER, support=X_SUPPORT),
    )


def _case(q_s: int, n: int = 60) -> _Case:
    """The audit's seeded interaction design, with two zero-weight rows."""
    rng = np.random.default_rng(1830)
    y = rng.uniform(1.0, 3.0, n)
    x = rng.uniform(0.0, 1.0, n)
    x_s = rng.normal(size=(n, q_s)) * 0.5 if q_s else None
    offset = rng.normal(size=n) * 0.2
    weights = rng.uniform(0.2, 3.0, n)
    weights[[i for i in (3, 17) if i < n]] = 0.0
    Theta = np.linspace(-1.5, 1.5, P)[:, None] + np.array([0.0, 0.3, -0.2])
    theta = np.concatenate([Theta.ravel(), np.array([0.25, -0.15])[:q_s]])
    return _Case(y, x, x_s, offset, weights, theta)


def _oracle_bases(case: _Case) -> tuple[Arr, Arr, Arr]:
    """Textbook ``a(y)``, ``a'(y)`` and ``b(x)``, independent of the library."""
    a, ad = O.bernstein(case.y, Y_ORDER, Y_SUPPORT)
    bx = O.bernstein(case.x, X_ORDER, X_SUPPORT)[0]
    return a, ad, bx


def _oracle_d_design(case: _Case) -> Arr:
    """Rows ``D_i = a'(y_i) ⊗ b(x_i)`` in C order."""
    _, ad, bx = _oracle_bases(case)
    return np.einsum("ij,ik->ijk", ad, bx).reshape(case.y.size, PQ)


def _oracle_h(case: _Case, theta: Arr) -> Arr:
    a, _, bx = _oracle_bases(case)
    g = np.einsum("ij,jk,ik->i", a, theta[:PQ].reshape(P, Q), bx)
    if case.x_s is not None:
        g = g * np.exp(0.5 * (case.x_s @ theta[PQ:]))
    return np.asarray(g + case.offset, dtype=np.float64)


def _oracle_design(
    case: _Case, link: str, theta: Arr, multiplier: float
) -> O.InteractionDesign:
    a, ad, bx = _oracle_bases(case)
    # Laplace: freeze each row's branch at θ so the complex step stays on one
    # smooth piece (no row of this design sits at the kink).
    branch = np.sign(_oracle_h(case, theta)) if link == "laplace" else None
    return O.InteractionDesign(
        link, a, ad, bx, case.x_s, case.offset, case.weights * multiplier, branch
    )


def _library_hessian(
    case: _Case,
    link: BaseDistribution,
    theta: Arr,
    *,
    multiplier: float = 1.0,
    offset: Arr | None = None,
) -> Arr:
    return hessian(
        theta,
        _basis(),
        case.y,
        X=case.x,
        base_distribution=link,
        weights=case.weights * multiplier,
        offset=case.offset if offset is None else offset,
        scaling=case.x_s,
    )


LINKS_SCALED: list[tuple[BaseDistribution, int]] = [
    (link, q_s)
    for link in O.LINKS
    for q_s in (0, 1, 2)
    # ADR 0003 Decision 5: the scaled interaction path rejects exponential.
    if not (link == "exponential" and q_s)
]


class TestOracle:
    """The closed form against the independent oracle (#183, R1: not R)."""

    @pytest.mark.parametrize("point", ["start", "tail"])
    @pytest.mark.parametrize("multiplier", [1.0, 1e4, 1e8])
    @pytest.mark.parametrize(("link", "q_s"), LINKS_SCALED)
    def test_matches_oracle(
        self, link: BaseDistribution, q_s: int, multiplier: float, point: str
    ) -> None:
        case = _case(q_s)
        theta = case.theta.copy()
        if point == "tail":
            theta[:PQ] *= 4.0
        d = _oracle_design(case, link, theta, multiplier)
        expected = O.hess_cs_richardson(d.F, theta)  # Hessian of F = NLL / W

        H = _library_hessian(case, link, theta, multiplier=multiplier)
        assert H.dtype == np.float64
        assert_allclose(H, H.T, rtol=0, atol=8 * np.finfo(float).eps * np.abs(H).max())
        # Largest error measured over this grid: 1.8e-11 (extreme-value tails).
        assert_allclose(H / d.W, expected, rtol=0, atol=1e-10)


class TestLogResponseBasis:
    """A log-response y-basis changes only the design rows: ``a(log y)`` and
    ``a'(log y)/y``. The oracle builds them from the textbook basis."""

    @pytest.mark.parametrize("q_s", [0, 1])
    @pytest.mark.parametrize("link", ["normal", "logistic", "min_extreme_value"])
    def test_log_bernstein_y_basis_matches_oracle(
        self, link: BaseDistribution, q_s: int
    ) -> None:
        case = _case(q_s)
        ib = InteractionBasis(
            y_basis=LogBernsteinBasis(order=Y_ORDER, support=Y_SUPPORT),
            x_basis=BernsteinBasis(order=X_ORDER, support=X_SUPPORT),
        )
        log_support = (float(np.log(Y_SUPPORT[0])), float(np.log(Y_SUPPORT[1])))
        a, ad_log = O.bernstein(np.log(case.y), Y_ORDER, log_support)
        bx = O.bernstein(case.x, X_ORDER, X_SUPPORT)[0]
        d = O.InteractionDesign(
            link, a, ad_log / case.y[:, None], bx, case.x_s, case.offset, case.weights
        )
        H = hessian(
            case.theta,
            ib,
            case.y,
            X=case.x,
            base_distribution=link,
            weights=case.weights,
            offset=case.offset,
            scaling=case.x_s,
        )
        assert_allclose(
            H / d.W, O.hess_cs_richardson(d.F, case.theta), rtol=0, atol=1e-10
        )


class TestFiniteDifferenceReference:
    """The FD Hessian stays a test reference; the two agree to FD accuracy."""

    @pytest.mark.parametrize("q_s", [0, 1, 2])
    @pytest.mark.parametrize("link", ["normal", "logistic", "min_extreme_value"])
    def test_matches_finite_difference(self, link: BaseDistribution, q_s: int) -> None:
        case = _case(q_s)
        H = _library_hessian(case, link, case.theta)
        H_fd = _hessian_interaction_fd(
            _InteractionDesign.build(_basis(), case.y, case.x, case.weights),
            case.theta,
            _get_dist(link),
            weights=case.weights,
            offset=case.offset,
            scaling=case.x_s,
        )
        assert_allclose(H, H_fd, rtol=1e-4, atol=1e-4 * np.abs(H).max())


class TestReductionToShift:
    """An intercept x-basis (q = 1) reduces the design to ``B``: the
    interaction Hessian is then the shift path's ``_hess_none``."""

    @pytest.mark.parametrize(
        ("link", "q_s"), [(link, q_s) for link, q_s in LINKS_SCALED if q_s < 2]
    )
    def test_intercept_x_basis_matches_shift_hessian(
        self, link: BaseDistribution, q_s: int
    ) -> None:
        case = _case(q_s)
        y_basis = BernsteinBasis(order=Y_ORDER, support=Y_SUPPORT)
        ib = InteractionBasis(y_basis=y_basis, x_basis=InterceptBasis(support=(0, 1)))
        theta = np.concatenate([np.linspace(-1.5, 1.5, P), case.theta[PQ:]])
        offset = case.offset.copy()
        if link == "laplace":
            # Row 0 sits exactly on the kink: h = h_0·f + (−h_0·f) = 0, with
            # h_0 evaluated by the library as both paths evaluate it.
            h0 = y_basis.evaluate(case.y[:1]) @ theta[:P]
            f0 = 1.0 if case.x_s is None else np.exp(0.5 * (case.x_s[0] @ theta[P:]))
            offset[0] = -float(h0[0] * f0)
        H_int = hessian(
            theta,
            ib,
            case.y,
            X=np.full((case.y.size, 1), 0.5),
            base_distribution=link,
            weights=case.weights,
            offset=offset,
            scaling=case.x_s,
        )
        H_shift = hessian(
            theta,
            y_basis,
            case.y,
            base_distribution=link,
            weights=case.weights,
            offset=offset,
            scaling=case.x_s,
        )
        assert_allclose(H_int, H_shift, rtol=1e-12, atol=1e-12)


class TestLaplaceKink:
    """At ``h = 0`` Laplace has no classical Hessian. The library uses the
    almost-everywhere curvature ``ψ' = 0`` and the gradient's subgradient
    ``ψ(0) = -sign(0) = 0``, as the shift path does. R's ``.mlt_hessian_exact``
    puts ``-(f''/f - (f'/f)²) = -1`` there instead; a single row on the kink
    is a null set, so the two describe the same model almost surely."""

    @pytest.mark.parametrize("q_s", [0, 1])
    def test_kink_row_uses_almost_everywhere_curvature(self, q_s: int) -> None:
        case = _case(q_s, n=1)
        theta = case.theta
        offset = -(_oracle_h(case, theta) - case.offset)  # h = 0 exactly
        assert _oracle_h(replace(case, offset=offset), theta)[0] == 0.0
        H = _library_hessian(case, "laplace", theta, offset=offset)
        D = _oracle_d_design(case)
        gp = float(D[0] @ theta[:PQ])
        expected = np.zeros((theta.size, theta.size))
        # c = r = 0 on the kink: only the log-Jacobian curvature survives.
        expected[:PQ, :PQ] = case.weights[0] * np.outer(D[0], D[0]) / gp**2
        assert_allclose(H, expected, rtol=1e-14, atol=0)


class TestEdgeAndErrorCases:
    def test_single_observation(self) -> None:
        case = _case(1, n=1)
        d = _oracle_design(case, "normal", case.theta, 1.0)
        H = _library_hessian(case, "normal", case.theta)
        assert H.shape == (PQ + 1, PQ + 1)
        assert_allclose(
            H / d.W, O.hess_cs_richardson(d.F, case.theta), rtol=0, atol=1e-10
        )

    @pytest.mark.parametrize("q_s", [0, 1])
    def test_empty_input_is_the_empty_sum(self, q_s: int) -> None:
        """As on the shift path, no rows give the zero matrix (fits refuse
        empty input earlier, #250)."""
        theta = _case(q_s).theta
        H = hessian(
            theta,
            _basis(),
            np.array([]),
            X=np.array([]),
            scaling=np.zeros((0, q_s)) if q_s else None,
        )
        assert H.shape == (theta.size, theta.size)
        assert_allclose(H, 0.0, rtol=0, atol=0)

    def test_missing_x_raises(self) -> None:
        case = _case(0)
        with pytest.raises(ValueError, match="requires X"):
            hessian(case.theta, _basis(), case.y)

    def test_nonpositive_derivative_raises(self) -> None:
        """``g' ≤ 0`` on a positive-weight row: log g' is undefined there."""
        case = _case(0)
        theta = -case.theta  # every Θ column decreasing
        with pytest.raises(InfeasibleParameterError, match="theta"):
            hessian(theta, _basis(), case.y, X=case.x)

    def test_nonpositive_derivative_on_zero_weight_row_is_ignored(self) -> None:
        """A zero-weight row contributes nothing, even where ``g' ≤ 0``."""
        case = _case(0, n=2)
        D = _oracle_d_design(case)
        # Minimum-norm move setting row 1's derivative to -1, row 0's unchanged.
        delta = np.linalg.lstsq(D, np.array([0.0, -1.0 - D[1] @ case.theta]))[0]
        theta = case.theta + delta
        assert D[0] @ theta > 0 > D[1] @ theta
        H = hessian(theta, _basis(), case.y, X=case.x, weights=np.array([1.0, 0.0]))
        H_row0 = hessian(theta, _basis(), case.y[:1], X=case.x[:1])
        assert_allclose(H, H_row0, rtol=0, atol=0)

    def test_nonfinite_theta_raises(self) -> None:
        case = _case(0)
        theta = case.theta.copy()
        theta[0] = np.nan
        with pytest.raises(InfeasibleParameterError):
            hessian(theta, _basis(), case.y, X=case.x)

    def test_overflowing_curvature_raises(self) -> None:
        """``-ψ' = exp(h)`` overflows for the min-extreme-value base at huge h."""
        case = _case(0)
        offset = np.full(case.y.size, 800.0)
        with np.errstate(over="ignore"), pytest.raises(InfeasibleParameterError):
            _library_hessian(case, "min_extreme_value", case.theta, offset=offset)


class TestProductionRoute:
    """``hessian()``, the eager ``hessian_`` and the polish never call the
    finite-difference Hessian."""

    @pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
    @pytest.mark.parametrize("solver", ["auglag", "trust-constr", "slsqp"])
    def test_fit_and_vcov_do_not_use_finite_differences(
        self, monkeypatch: pytest.MonkeyPatch, solver: str, scaled: bool
    ) -> None:
        def refuse(*args: object, **kwargs: object) -> Arr:
            raise AssertionError("finite-difference Hessian called in production")

        monkeypatch.setattr(likelihood_module, "_hessian_interaction_fd", refuse)
        assert not hasattr(optimizer_module, "_hessian_interaction_fd")
        case = _case(1 if scaled else 0, n=150)
        model = ConditionalTransformationModel(
            basis=_basis(),
            scaling=case.x_s,
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        )
        if scaled:
            # Weighted, with two zero-weight rows, on the scaled path.
            with pytest.warns(UserWarning, match="experimental"):
                model.fit(case.y, case.x, weights=case.weights)
            H = _library_hessian(case, "normal", model.theta_, offset=np.zeros(150))
            assert_allclose(model.hessian_, H, rtol=1e-12, atol=0)
        else:
            model.fit(case.y, case.x)
        assert np.all(np.isfinite(model.vcov()))


# ---------------------------------------------------------------------------
# R reference: unscaled interacting CTMs (reference/generate_reference.R,
# block "Interacting CTM observed information and vcov", issue #118).
# ---------------------------------------------------------------------------

R_LABELS = ["normal", "logistic", "min_extreme_value", "normal_weighted"]
R_Y_ORDER, R_X_ORDER = 3, 2  # p = 4 != q = 3, as in the R block


@dataclass(frozen=True)
class _RReference:
    """One R fit: its inputs, R's θ (C order), logLik, Hessian and vcov."""

    ib: InteractionBasis
    y: Arr
    x: Arr
    weights: Arr | None
    dist: BaseDistribution
    theta: Arr
    loglik: float
    hessian: Arr
    vcov: Arr


def _load_r(label: str) -> _RReference:
    names = ["y", "x", "weights", "support"]
    stems = [f"{label}_{k}" for k in ("theta", "loglik", "hessian", "vcov")]
    paths = [REF_DIR / f"interaction_hessian_{s}.txt" for s in names + stems]
    if not all(p.exists() for p in paths):
        pytest.skip(
            "interaction_hessian_* fixtures not generated — run "
            "Rscript reference/generate_reference.R"
        )
    y, x, weights, support, theta, loglik, H, V = (np.loadtxt(p) for p in paths)
    y_support = (float(support[0]), float(support[1]))
    dists: dict[str, BaseDistribution] = {
        "normal": "normal",
        "logistic": "logistic",
        "min_extreme_value": "min_extreme_value",
    }
    return _RReference(
        ib=InteractionBasis(
            y_basis=BernsteinBasis(order=R_Y_ORDER, support=y_support),
            x_basis=BernsteinBasis(order=R_X_ORDER, support=(0.0, 1.0)),
        ),
        y=y,
        x=x,
        weights=weights if label.endswith("_weighted") else None,
        dist=dists[label.removesuffix("_weighted")],
        theta=theta,
        loglik=float(loglik),
        hessian=H,
        vcov=V,
    )


def _r_hessian(r: _RReference, theta: Arr) -> Arr:
    return hessian(theta, r.ib, r.y, X=r.x, base_distribution=r.dist, weights=r.weights)


class TestRReference:
    @pytest.mark.parametrize("label", R_LABELS)
    def test_hessian_matches_r_at_r_theta(self, label: str) -> None:
        """Same-θ parity with R's analytic ``.mlt_hessian_exact``."""
        r = _load_r(label)
        H = _r_hessian(r, r.theta)
        assert_allclose(H, r.hessian, rtol=1e-6, atol=1e-10)
        assert_allclose(np.linalg.inv(H), r.vcov, rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("solver", ["auglag", "trust-constr"])
    @pytest.mark.parametrize("label", R_LABELS)
    def test_fitted_vcov_matches_r(self, label: str, solver: SolverName) -> None:
        """``vcov()`` of mltpy's own fit against R ``vcov(fit)``.

        The fits end at different points: mltpy's log-likelihood is higher
        than R's in every case (by 4.6e-9 to 3.4e-6; θ differs by up to
        6.7e-3 on the logistic fit, where R stops early), and auglag, SLSQP
        and trust-constr agree with each other. ``vcov`` inherits that θ gap
        through ``H(θ)`` (measured at most 1.3e-4 of ``max|V|``), so this
        check departs from the rtol 1e-6 R standard and is in the matrix's
        scale. The same-θ test above holds the Hessian and its inverse to
        that standard, and ``vcov()`` here must be exactly the inverse of the
        closed form at mltpy's θ.
        """
        r = _load_r(label)
        model = ConditionalTransformationModel(
            basis=r.ib,
            base_distribution=r.dist,
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        )
        model.fit(r.y, r.x, weights=r.weights)
        assert_allclose(model.result_.log_likelihood, r.loglik, rtol=1e-6, atol=1e-10)
        H = _r_hessian(r, model.theta_)
        assert_allclose(model.hessian_, H, rtol=1e-12, atol=0)
        V = model.vcov()
        assert_allclose(V, np.linalg.inv(H), rtol=1e-10, atol=1e-12)
        assert_allclose(V, r.vcov, rtol=0, atol=5e-4 * np.abs(r.vcov).max())
