"""Only observation-wise exponential support rows select sparse trust-constr."""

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


@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
@pytest.mark.parametrize("link", ["normal", "exponential"])
@pytest.mark.parametrize(
    "path",
    [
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
    ],
)
def test_constraint_routing(
    solver: str, link: str, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    y = np.linspace(0.1, 0.9, 6)
    X = np.linspace(-0.5, 0.5, len(y))[:, None]
    basis = BernsteinBasis(order=2, support=(0.0, 1.0))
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
        basis = InteractionBasis(basis, xb)
    pinned = path in ("pinned", "scaled_pinned")
    sparse = (
        solver == "trust-constr"
        and link == "exponential"
        and path not in ("intercept", "scale_only", "empty_shift")
    )
    calls = []

    # SciPy's heterogeneous kwargs include callbacks, constraints and options.
    def inspect(fun: S.Objective, x0: S.Arr, **kwargs: Any) -> OptimizeResult:
        calls.append(kwargs)
        options = kwargs["options"]
        expected = {"maxiter": 1000, "ftol" if solver == "slsqp" else "gtol": 1e-8}
        if solver == "trust-constr":
            expected["xtol"] = 1e-8
        if solver == "trust-constr" and not path.startswith("interaction"):
            expected["initial_barrier_parameter"] = 1e-8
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
                assert np.asarray(c.hess(x0, np.ones(len(y)))).shape == (
                    len(x0),
                    len(x0),
                )
            else:
                assert isinstance(c["jac"](x0), np.ndarray)
        return OptimizeResult(x=x0, success=True, nit=0, message="routing test")

    monkeypatch.setattr(opt, "minimize", inspect)
    opt.optimize(
        basis,
        y,
        X=X,
        scaling=scaling,
        offset=offset,
        base_distribution=link,
        config=opt.OptimizerConfig(
            solver=solver,
            tol=1e-8,
            polish=False,
            max_restarts=0,
            random_state=210,
            fixed_params={3: 0.1} if pinned else None,
            lower=None if path.startswith("interaction") else 0.2,
        ),
    )
    assert len(calls) == 1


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

    monkeypatch.setattr(opt, "minimize", inspect)
    # The injected endpoint violates support and is no longer returned as a fit.
    with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
        opt.optimize(
            BernsteinBasis(1, (0.0, 1.0)),
            np.array([0.2, 0.5, 0.8]),
            X=np.array([[-1.0], [0.0], [1.0]]),
            base_distribution="exponential",
            config=opt.OptimizerConfig(
                solver="trust-constr",
                fixed_params={1: 0.0},
                max_restarts=0,
                polish=False,
            ),
        )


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

    monkeypatch.setattr(opt, "minimize", dense_minimize)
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
