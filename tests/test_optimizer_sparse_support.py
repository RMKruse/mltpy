"""Only observation-wise exponential support rows select sparse trust-constr."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import (
    LinearConstraint,
    NonlinearConstraint,
    OptimizeResult,
    minimize,
)
from scipy.sparse import isspmatrix_csr

import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis, InterceptBasis
from mltpy.likelihood import negative_log_likelihood
from mltpy.variables import CensoredData, CensoringType

ROUTES = [
    "shift",
    "scaled",
    "scaled_offset",
    "pinned",
    "scaled_pinned",
    "intercept",
    "scale_only",
    "empty_shift",
    "interaction",
    "interaction_intercept",
]


def _routing_fit(
    path: str, link: str, solver: str, *, tol: float = 1e-8, polish: bool = False
) -> None:
    """Fit the six-point routing design of ``path`` (``minimize`` is stubbed)."""
    y = np.linspace(0.1, 0.9, 6)
    X: S.Arr | None = np.linspace(-0.5, 0.5, len(y))[:, None]
    shift_basis = BernsteinBasis(order=2, support=(0.0, 1.0))
    basis: BernsteinBasis | InteractionBasis = shift_basis
    scaling = (
        X
        if path in ("scaled", "scaled_offset", "scaled_pinned", "scale_only")
        else None
    )
    offset = np.linspace(-0.1, 0.2, len(y))
    if path in ("intercept", "scale_only", "scaled_offset"):
        X = None
    if path == "scale_only":
        offset = np.zeros(len(y))
    if path == "empty_shift":
        X = np.zeros((len(y), 0))
    if path.startswith("interaction"):
        xb = (
            InterceptBasis((-0.5, 0.5))
            if path.endswith("intercept")
            else BernsteinBasis(1, (-0.5, 0.5))
        )
        basis = InteractionBasis(shift_basis, xb)
    pinned = path in ("pinned", "scaled_pinned")
    opt.optimize(
        basis,
        y,
        X=X,
        scaling=scaling,
        offset=offset,
        base_distribution=link,
        config=opt.OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            tol=tol,
            polish=polish,
            max_restarts=0,
            random_state=210,
            fixed_params={3: 0.1} if pinned else None,
            lower=None if path.startswith("interaction") else 0.2,
        ),
    )


def _support_rows(solver: str, link: str, path: str) -> bool:
    """Observation-wise exponential support rows on trust-constr (#210)."""
    return (
        solver == "trust-constr"
        and link == "exponential"
        and path not in ("intercept", "scale_only", "empty_shift")
    )


def _assert_exact_hessian(
    fun: S.Objective, hess: Callable[[S.Arr], S.Arr] | None, x0: S.Arr
) -> None:
    """``hess`` is the Hessian of the objective ``fun`` that SciPy minimises."""
    assert hess is not None
    H = np.asarray(hess(x0))
    eps = 1e-6
    fd = np.column_stack(
        [(fun(x0 + e)[1] - fun(x0 - e)[1]) / (2 * eps) for e in np.eye(len(x0)) * eps]
    )
    assert_allclose(H, H.T, rtol=0, atol=1e-12)
    assert_allclose(H, fd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("tol", [1e-8, 1e-12])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
@pytest.mark.parametrize("link", ["normal", "exponential"])
@pytest.mark.parametrize("path", ROUTES)
def test_constraint_routing(
    tol: float, solver: str, link: str, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Options and constraint representation of every SciPy route.

    Exact-Hessian trust-constr attempts start at the fixed initial barrier
    1e-6 whatever ``tol`` (ADR 0012, Decision 1). They are every shift path
    here and, since ADR 0012 Decision 5, every interaction path without
    support rows, whose ``hess`` is the closed form on F's mean-weight scale.
    Interaction support-row designs run on BFGS with SciPy's default barrier.
    """
    sparse = _support_rows(solver, link, path)
    calls = []

    # SciPy's heterogeneous kwargs include callbacks, constraints and options.
    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        calls.append(kwargs)
        options = kwargs["options"]
        expected = {"maxiter": 1000, "ftol" if solver == "slsqp" else "gtol": tol}
        if solver == "trust-constr":
            expected["xtol"] = tol
        if solver == "trust-constr" and not (path.startswith("interaction") and sparse):
            _assert_exact_hessian(fun, kwargs["hess"], x0)
            expected["initial_barrier_parameter"] = 1e-6
        elif solver == "trust-constr":
            assert kwargs.get("hess") is None
        if sparse:
            expected.update(
                sparse_jacobian=True, factorization_method="AugmentedSystem"
            )
        assert options == expected
        for c in kwargs["constraints"]:
            if isinstance(c, LinearConstraint):
                assert isspmatrix_csr(c.A) == sparse
                assert c.A.shape[1] == len(x0)
            elif isinstance(c, NonlinearConstraint):
                J = c.jac(x0)
                assert isspmatrix_csr(J) == sparse
                dense = J.toarray() if sparse else J
                eps = 1e-6
                eye = np.eye(len(x0)) * eps
                fd = np.column_stack(
                    [(c.fun(x0 + e) - c.fun(x0 - e)) / (2 * eps) for e in eye]
                )
                assert_allclose(dense, fd, atol=1e-9, rtol=1e-9)
                assert np.asarray(c.hess(x0, np.ones(6))).shape == (
                    len(x0),
                    len(x0),
                )
            else:
                assert isinstance(c["jac"](x0), np.ndarray)
        return OptimizeResult(x=x0, success=True, nit=0, message="routing test")

    monkeypatch.setattr("mltpy._attempt.minimize", inspect)
    _routing_fit(path, link, solver, tol=tol)
    assert len(calls) == 1


@pytest.mark.filterwarnings("ignore:overflow encountered in exp:RuntimeWarning")
@pytest.mark.parametrize("case", ["laplace", "undefined start"])
def test_interaction_trust_constr_keeps_bfgs(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interaction trust-constr routes that stay on BFGS (ADR 0012, Decision 5).

    Laplace fits keep BFGS: with ψ' = 0 off and on the kink, Newton's model
    has no curvature in h. An attempt whose start NLL is undefined keeps
    BFGS with SciPy's default options, as on the shift path; here the
    minimum extreme value log-density overflows at the linear start.
    """
    seen: list[dict[str, Any]] = []

    # SciPy's heterogeneous kwargs include callbacks, constraints and options.
    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        seen.append(kwargs)
        return OptimizeResult(x=x0, success=True, status=1, nit=0, message="test")

    monkeypatch.setattr("mltpy._attempt.minimize", inspect)
    if case == "laplace":
        _routing_fit("interaction", "laplace", "trust-constr")
    else:
        # The injected endpoint is the undefined start, never a fit.
        with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
            opt.optimize(
                InteractionBasis(
                    BernsteinBasis(2, (0.0, 1.0)), BernsteinBasis(1, (-0.5, 0.5))
                ),
                np.linspace(0.1, 0.9, 6),
                X=np.linspace(-0.5, 0.5, 6)[:, None],
                offset=np.full(6, 800.0),
                base_distribution="min_extreme_value",
                config=opt.OptimizerConfig(
                    solver="trust-constr", tol=1e-8, max_restarts=0, polish=False
                ),
            )
    assert len(seen) == 1
    assert seen[0]["method"] == "trust-constr"
    assert seen[0].get("hess") is None
    assert seen[0]["options"] == {"maxiter": 1000, "gtol": 1e-8, "xtol": 1e-8}


@pytest.mark.parametrize("polish_outcome", ["accepted", "declined"])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
@pytest.mark.parametrize("link", ["normal", "exponential"])
@pytest.mark.parametrize("path", ROUTES)
def test_refinement_routing(
    polish_outcome: str,
    solver: str,
    link: str,
    path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Which refinement each SciPy route runs (ADR 0012, Decision 2, amended).

    Support-row trust-constr attempts run the active-set polish first, on full
    θ with every pin as an equality row and the scaled support rows as the
    nonlinear block. Only when it proposes no accepted candidate does the
    SLSQP refinement run. Every other route runs the SLSQP refinement on
    this successful attempt and never the active-set polish (Decision 6
    polishes only attempts the refinement skips; see the next test).
    """
    support = _support_rows(solver, link, path)
    methods: list[str] = []
    problems: list[Any] = []

    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        methods.append(kwargs["method"])
        return OptimizeResult(
            x=x0.copy(), success=True, status=1, nit=0, message="routing test"
        )

    def polish(result: OptimizeResult, problem: Any, **kwargs: Any) -> Any:
        problems.append(problem)
        if polish_outcome == "declined":
            return result
        return OptimizeResult({**result, "message": "polished"})

    monkeypatch.setattr("mltpy._attempt.minimize", inspect)
    monkeypatch.setattr(opt, "_polish_scipy_attempt", polish)
    _routing_fit(path, link, solver, polish=True)
    assert methods[0] == solver
    assert len(problems) == (1 if support else 0)
    refined = not support or polish_outcome == "declined"
    assert methods[1:] == (["slsqp"] if refined else [])
    if support and not path.startswith("interaction"):
        problem = problems[0]
        assert problem.C.shape[1] == problem.A.shape[1]
        assert (problem.nonlinear is not None) == path.startswith("scaled")
        pins = {int(np.flatnonzero(row)[0]) for row in problem.C}
        assert pins == ({0, 3} if path.endswith("pinned") else {0})


@pytest.mark.parametrize("polish_outcome", ["accepted", "declined"])
@pytest.mark.parametrize("exit_", ["success", "maxiter", "no budget"])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
@pytest.mark.parametrize("link", ["normal", "laplace", "exponential"])
@pytest.mark.parametrize("path", ROUTES)
def test_polish_runs_where_the_refinement_does_not(
    polish_outcome: str,
    exit_: str,
    solver: str,
    link: str,
    path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADR 0012, Decision 6: the polish covers the attempts SLSQP skips.

    On trust-constr fits without support rows (Laplace included) an attempt
    is polished exactly when the SLSQP refinement would not refine it: a raw
    failure (``maxiter``) or no ``max_iter`` budget left. A successful
    attempt with budget left is refined and not polished. Support-row
    attempts are polished whatever their exit, and SLSQP-solver attempts
    never. The refinement runs only on a successful attempt with budget
    left whose polish, if any, proposed no accepted candidate.

    The routing design's Laplace fits are kink fits (exact rows): there
    every attempt of both solvers gets the kink-aware polish, after the SLSQP
    refinement wherever it runs (ADR 0008, amendment of 2026-12-08,
    Decision 4).
    """
    support = _support_rows(solver, link, path)
    skips = exit_ != "success"
    attempts: list[str] = []
    refinements: list[str] = []
    problems: list[Any] = []

    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        if kwargs["method"] == "slsqp" and attempts:
            refinements.append("slsqp")
        else:
            attempts.append(kwargs["method"])
        return OptimizeResult(
            x=x0.copy(),
            success=exit_ != "maxiter",
            status=0 if exit_ == "maxiter" else 1,
            nit=1000 if skips else 0,
            message="routing test",
        )

    def polish(result: OptimizeResult, problem: Any, **kwargs: Any) -> Any:
        problems.append(problem)
        if polish_outcome == "declined":
            return result
        return OptimizeResult({**result, "message": "polished"})

    monkeypatch.setattr("mltpy._attempt.minimize", inspect)
    monkeypatch.setattr(opt, "_polish_scipy_attempt", polish)
    _routing_fit(path, link, solver, polish=True)
    assert set(attempts) == {solver}
    kink_fit = link == "laplace"
    polished = kink_fit or (solver == "trust-constr" and (support or skips))
    assert len(problems) == (len(attempts) if polished else 0)
    assert all((p.kink is not None) == kink_fit for p in problems)
    refined = not skips and (
        kink_fit or not (polished and polish_outcome == "accepted")
    )
    assert len(refinements) == (len(attempts) if refined else 0)
    if polished and not path.startswith("interaction"):
        pins = {int(np.flatnonzero(row)[0]) for row in problems[0].C}
        assert pins == ({0, 3} if path.endswith("pinned") else {0})


def test_refinement_skips_above_1000_rows() -> None:
    """The row cap of the SLSQP refinement, shared with the polish trigger."""
    result = OptimizeResult(x=np.zeros(2), success=True, nit=0)
    config = {"polish": True, "max_iter": 1000}
    rows = [
        LinearConstraint(np.ones((600, 2)), lb=0.0),
        {"type": "ineq", "fun": lambda t: np.zeros(400)},
    ]
    assert not opt._refinement_skips(result, rows, **config)
    rows.append(LinearConstraint(np.ones((1, 2)), lb=0.0))
    assert opt._refinement_skips(result, rows, **config)
    assert opt._refinement_skips(result, [], polish=False, max_iter=1000)


def test_sparse_options_survive_undefined_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        assert kwargs["hess"] is None
        assert kwargs["options"] == {
            "maxiter": 1000,
            "gtol": 1e-12,
            "xtol": 1e-12,
            "sparse_jacobian": True,
            "factorization_method": "AugmentedSystem",
        }
        assert all(isspmatrix_csr(c.A) for c in kwargs["constraints"])
        return OptimizeResult(
            x=np.array([-0.2, 0.0]), success=True, nit=0, message="test"
        )

    monkeypatch.setattr("mltpy._attempt.minimize", inspect)
    # The injected endpoint violates support and is no longer returned as a fit.
    # Covariates of one sign leave θ0 and β free under the pin θ1 = 0; with
    # x of both signs (and a zero) the pin would force θ0 = β = 0 (ADR 0010
    # Decision 10, #262) and no solver would run.
    with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
        opt.optimize(
            BernsteinBasis(1, (0.0, 1.0)),
            np.array([0.2, 0.5, 0.8]),
            X=np.array([[1.0], [2.0], [3.0]]),
            base_distribution="exponential",
            config=opt.OptimizerConfig(
                solver="trust-constr",
                fixed_params={1: 0.0},
                max_restarts=0,
                polish=False,
            ),
        )


@pytest.mark.parametrize("tol", [1e-8, 1e-12])
def test_exponential_interval_attempts_keep_bfgs_without_a_barrier(
    tol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BFGS attempts keep SciPy's default barrier (ADR 0012, Decision 1)."""
    seen: list[dict[str, Any]] = []

    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        seen.append(kwargs)
        return OptimizeResult(x=x0, success=True, status=1, nit=0, message="test")

    monkeypatch.setattr("mltpy._attempt.minimize", inspect)
    mid = np.linspace(0.2, 0.8, 8)
    opt.optimize(
        BernsteinBasis(2, (0.0, 1.0)),
        CensoredData.interval_censored(mid - 0.1, mid + 0.1),
        X=np.linspace(-0.5, 0.5, len(mid))[:, None],
        censoring=CensoringType.INTERVAL,
        base_distribution="exponential",
        config=opt.OptimizerConfig(
            solver="trust-constr", tol=tol, max_restarts=0, polish=False
        ),
    )
    assert len(seen) == 1
    assert seen[0]["hess"] is None
    assert "initial_barrier_parameter" not in seen[0]["options"]
    assert seen[0]["options"]["gtol"] == tol


@pytest.mark.parametrize("case", ["shift", "interaction", "reference"])
def test_dense_sparse_equivalence_passes_independent_gates(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(210)
    y = rng.uniform(0.05, 0.95, 40)
    X = rng.uniform(-0.5, 0.5, (len(y), 1))
    offset = rng.uniform(-0.2, 0.2, len(y))
    order = 2
    if case == "reference":
        ref = Path(__file__).resolve().parents[1] / "reference"
        y = np.loadtxt(ref / "mlt_exponential_offset_y.txt")
        X = np.loadtxt(ref / "mlt_exponential_offset_x.txt")[:, None]
        offset = np.loadtxt(ref / "mlt_exponential_offset_offset.txt")
        order = 3
    p = order + 1
    basis = BernsteinBasis(order, (0.0, 1.0))
    D = np.diff(np.eye(p), axis=0)
    if case == "interaction":
        basis = InteractionBasis(basis, BernsteinBasis(1, (-0.5, 0.5)))
        a, ad = O.bernstein(y, 2, (0.0, 1.0))
        bx, _ = O.bernstein(X[:, 0], 1, (-0.5, 0.5))
        oracle = O.InteractionDesign("exponential", a, ad, bx, offset=offset)
        F = oracle.F
        A = np.vstack([np.kron(D, np.eye(2)), np.c_[bx, np.zeros((len(y), 4))]])
        anchor = np.repeat([0.2, 0.7, 1.2], 2)
    else:
        oracle = O.Design("exponential", order, (0.0, 1.0), y, y, y, X=X, offset=offset)

        def F(t: S.Arr) -> O.Scalar:
            return O.mean_nll(oracle, t)

        A = np.vstack(
            [
                np.c_[D, np.zeros(p - 1)],
                np.c_[np.ones(len(y)), np.zeros((len(y), p - 1)), X],
            ]
        )
        anchor = np.r_[np.linspace(0.2, 1.2, p), 0.0]

    b = np.r_[np.zeros(len(A) - len(y)), -offset]

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        result = negative_log_likelihood(
            t,
            basis,
            y,
            X=X,
            offset=offset,
            base_distribution="exponential",
            gradient=True,
        )
        assert isinstance(result, tuple)
        return result

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        return float(np.real(F(t))) * len(y), O.grad_complex_step(F, t) * len(y)

    problem = S.Problem(
        len(y),
        library,
        independent,
        A,
        b,
        np.zeros((0, len(anchor))),
        np.zeros(0),
        anchor,
        definition=oracle,
    )
    config = opt.OptimizerConfig(
        solver="trust-constr", tol=1e-13, max_restarts=0, random_state=210
    )
    sparse = opt.optimize(
        basis, y, X=X, offset=offset, base_distribution="exponential", config=config
    )

    def dense_minimize(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        for c in kwargs["constraints"]:
            if isspmatrix_csr(c.A):
                c.A = c.A.toarray()
        kwargs["options"].pop("sparse_jacobian", None)
        kwargs["options"].pop("factorization_method", None)
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr("mltpy._attempt.minimize", dense_minimize)
    dense = opt.optimize(
        basis, y, X=X, offset=offset, base_distribution="exponential", config=config
    )
    for result in (dense, sparse):
        out = S.accept(problem, result.theta)
        checked = out["strict"]
        assert checked["verdict"] == "accepted", checked
        assert out["convex"]["verdict"] == "certified", out["convex"]  # ADR 0009
        assert out["mfcq"]["verdict"] == "certified", out["mfcq"]  # ADR 0011
        if case == "reference":
            assert_allclose(
                result.log_likelihood,
                np.loadtxt(ref / "mlt_exponential_offset_ll.txt"),
                rtol=1e-6,
                atol=1e-10,
            )
    assert abs((dense.log_likelihood - sparse.log_likelihood) / len(y)) <= 1e-9


def _all_active_exponential(
    variant: str, n: int = 50
) -> tuple[BernsteinBasis, S.Arr, S.Arr, S.Arr | None, S.Arr, S.Problem]:
    """The all-active exponential designs of the #238 witness comment.

    Order 6, two normal covariates, every support row active at the MLE;
    ``variant`` adds a normal scale covariate and sets the offset (0.2 or 0).
    Returns the basis, data and the independent checker problem.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2))
    Xs = None if variant == "unscaled_0.2" else rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    offset = np.full(n, 0.0 if variant == "scaled_0" else 0.2)
    support = (0.0, float(y.max()) * 1.01)
    basis = BernsteinBasis(6, support)
    oracle = O.Design("exponential", 6, support, y, y, y, X=X, Xs=Xs, offset=offset)
    p, q_s = 7, 0 if Xs is None else 1

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        out = negative_log_likelihood(
            t,
            basis,
            y,
            X=X,
            scaling=Xs,
            offset=offset,
            base_distribution="exponential",
            gradient=True,
        )
        assert isinstance(out, tuple)
        return out

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        F = lambda u: O.mean_nll(oracle, u)  # noqa: E731
        return float(np.real(F(t))) * n, O.grad_complex_step(F, t) * n

    D = np.c_[np.diff(np.eye(p), axis=0), np.zeros((p - 1, 2 + q_s))]
    nl = None
    A, b = D, np.zeros(p - 1)
    if Xs is None:
        A = np.vstack([D, np.c_[np.ones(n), np.zeros((n, p - 1)), X]])
        b = np.r_[b, -offset]
    else:
        scale = Xs

        def nl(t: S.Arr) -> tuple[S.Arr, S.Arr]:
            fac = np.exp(0.5 * (scale @ t[p + 2 :]))
            g = t[0] * fac + X @ t[p : p + 2] + offset
            J = np.c_[fac, np.zeros((n, p - 1)), X, 0.5 * t[0] * fac[:, None] * scale]
            return g, J

    anchor = np.r_[np.linspace(0.0, 1.0, p), np.zeros(2 + q_s)]
    problem = S.Problem(
        n,
        library,
        independent,
        A,
        b,
        np.zeros((0, p + 2 + q_s)),
        np.zeros(0),
        anchor,
        nl=nl,
        definition=oracle,
    )
    return basis, y, X, Xs, offset, problem


@pytest.mark.parametrize("variant", ["unscaled_0.2", "scaled_0.2", "scaled_0"])
def test_fixed_barrier_keeps_a_feasible_start_feasible(
    variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR 0012, cause 1: the initial barrier no longer follows ``tol``.

    From the package start (strictly feasible with offset 0.2), the exact-
    Hessian attempt with the old barrier ``tol = 1e-12`` ends in status 4
    outside the support, and with no retries ``optimize`` raises. With the
    fixed barrier 1e-6 it ends feasible, and the returned point is accepted
    by the independent checker (#238's witness comment).
    """
    basis, y, X, Xs, offset, problem = _all_active_exponential(variant)
    g0 = problem.A @ problem.anchor - problem.b
    if problem.nl is not None:
        g0 = np.r_[g0, problem.nl(problem.anchor)[0]]
    assert g0.min() >= 0.0
    if variant.endswith("0.2"):
        assert g0[6:].min() >= 0.2  # every support row strictly feasible
    raw: list[OptimizeResult] = []

    def spy(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        assert_allclose(x0, problem.anchor, rtol=0, atol=0)
        out = minimize(fun, x0, **kwargs)
        raw.append(out)
        return out

    monkeypatch.setattr("mltpy._attempt.minimize", spy)

    def fit() -> opt.OptimizationResult:
        return opt.optimize(
            basis,
            y,
            X=X,
            scaling=Xs,
            offset=offset,
            base_distribution="exponential",
            config=opt.OptimizerConfig(
                solver="trust-constr", max_restarts=0, random_state=0
            ),
        )

    with monkeypatch.context() as old:
        old.setattr(opt, "_TRUST_CONSTR_BARRIER", 1e-12)
        with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
            fit()
    assert raw[0].status == 4 and raw[0].constr_violation > 1e-8
    raw.clear()
    result = fit()
    assert raw[0].status in (1, 2) and raw[0].constr_violation == 0.0
    assert S.accept(problem, result.theta)["accepted"]


def test_polish_removes_interaction_barrier_bias() -> None:
    """ADR 0012, cause 2: interaction trust-constr stops barrier-biased.

    BFGS with SciPy's default barrier stops with the support rows just off
    their boundary (stationarity about 0.4 at τ = 1e-8). The design has
    1,006 rows, so no SLSQP refinement ran; the active-set polish inside the
    attempt puts the rows on their boundary and the point is accepted.
    """
    n, order = 1000, 3
    rng = np.random.default_rng(2)
    x = rng.uniform(size=n)
    y = 0.05 + 0.9 / (1 + np.exp(-((x - 0.5) + rng.logistic(size=n)) / 2))
    X, offset = x[:, None], np.zeros(n)
    basis = InteractionBasis(
        BernsteinBasis(order, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
    )
    a, ad = O.bernstein(y, order, (0.0, 1.0))
    bx, _ = O.bernstein(x, 1, (0.0, 1.0))
    oracle = O.InteractionDesign("exponential", a, ad, bx, offset=offset)
    p = order + 1

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        out = negative_log_likelihood(
            t,
            basis,
            y,
            X=X,
            offset=offset,
            base_distribution="exponential",
            gradient=True,
        )
        assert isinstance(out, tuple)
        return out

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        return float(np.real(oracle.F(t))) * n, O.grad_complex_step(oracle.F, t) * n

    A = np.vstack(
        [
            np.kron(np.diff(np.eye(p), axis=0), np.eye(2)),
            np.c_[bx, np.zeros((n, 2 * p - 2))],
        ]
    )
    problem = S.Problem(
        n,
        library,
        independent,
        A,
        np.r_[np.zeros(len(A) - n), -offset],
        np.zeros((0, 2 * p)),
        np.zeros(0),
        np.repeat(np.linspace(0.0, 1.0, p), 2),
        definition=oracle,
    )

    def fit(polish: bool) -> opt.OptimizationResult:
        return opt.optimize(
            basis,
            y,
            X=X,
            offset=offset,
            base_distribution="exponential",
            config=opt.OptimizerConfig(
                solver="trust-constr", max_restarts=0, random_state=0, polish=polish
            ),
        )

    raw, polished = fit(False), fit(True)
    raw_out = S.accept(problem, raw.theta)
    assert not raw_out["accepted"]
    assert raw_out["strict"]["per_threshold"]["1e-08"]["stationarity"] > 0.1
    out = S.accept(problem, polished.theta)
    assert out["accepted"], out
    assert polished.raw_status == raw.raw_status
    assert polished.solver_message.startswith(f"trust-constr: {raw.solver_message}; ")
    assert "active-set polish" in polished.solver_message
    assert np.max(np.abs(polished.theta - raw.theta)) < 1e-5
    assert polished.log_likelihood >= raw.log_likelihood
