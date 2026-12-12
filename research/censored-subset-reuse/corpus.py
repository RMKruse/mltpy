"""Bit-identity corpus for #220: fits and derivatives before and after.

Run once against a baseline source tree and once against the branch:

    PYTHONPATH=<baseline>/src python corpus.py baseline.npz
    PYTHONPATH=src python corpus.py branch.npz
    python compare.py baseline.npz branch.npz

Each case fits with :func:`mltpy.optimizer.optimize` and records the fitted ``theta``,
the reported log-likelihood, the verdict, the solver and the search record,
then the public NLL, gradient, Hessian and score matrix at the fitted point
(raw weights). Two ``Coxph`` model fits add ``vcov``, ``estfun`` and the
profile ``confint`` (whose refits each prepare their own design). A case
whose fit raises records the exception's type and message instead, so a
changed error is a difference too.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mltpy import BernsteinBasis, CensoredData, CensoringType, OptimizerConfig
from mltpy.likelihood import hessian, negative_log_likelihood, score_matrix
from mltpy.optimizer import optimize

N = 160


@dataclass
class Case:
    name: str
    y: NDArray[np.float64] | CensoredData
    censoring: CensoringType
    dist: str
    X: NDArray[np.float64] | None = None
    weights: NDArray[np.float64] | None = None
    offset: NDArray[np.float64] | None = None
    scaling: NDArray[np.float64] | None = None
    solver: str = "auglag"
    order: int = 5
    extra: dict[str, Any] = field(default_factory=dict)


def _support(y: NDArray[np.float64] | CensoredData) -> tuple[float, float]:
    if isinstance(y, CensoredData):
        vals = np.concatenate([y.lower, y.upper, y.exact])
        if y.trunc_lower is not None:
            vals = np.concatenate([vals, y.trunc_lower])
        if y.trunc_upper is not None:
            vals = np.concatenate([vals, y.trunc_upper])
    else:
        vals = np.asarray(y)
    vals = vals[np.isfinite(vals)]
    lo, hi = float(vals.min()), float(vals.max())
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def _data(seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 2))
    y = np.exp(0.4 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.6, size=N)) + 0.2
    return y, X


def _zero_weights(seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed + 1000)
    w = rng.uniform(0.5, 2.0, size=N)
    w[rng.choice(N, size=N // 8, replace=False)] = 0.0
    return w


def _offset(seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed + 2000)
    return rng.normal(scale=0.2, size=N)


def _scaling(X: NDArray[np.float64]) -> NDArray[np.float64]:
    return X[:, :1].copy()


def _right(seed: int, frac: float = 0.3) -> CensoredData:
    y, _ = _data(seed)
    rng = np.random.default_rng(seed + 3000)
    return CensoredData.right_censored(y, rng.uniform(size=N) < frac)


def _left(seed: int) -> CensoredData:
    y, _ = _data(seed)
    rng = np.random.default_rng(seed + 3000)
    return CensoredData.left_censored(y, rng.uniform(size=N) < 0.3)


def _interval_mix(seed: int) -> CensoredData:
    """Exact, right-, left- and interval-censored rows together."""
    y, _ = _data(seed)
    rng = np.random.default_rng(seed + 4000)
    kind = rng.choice(4, size=N, p=[0.3, 0.2, 0.2, 0.3])
    exact = np.where(kind == 0, y, np.nan)
    lower = np.where(kind == 2, -np.inf, np.where(kind == 3, y * 0.8, y))
    upper = np.where(kind == 1, np.inf, np.where(kind == 3, y * 1.25, y))
    return CensoredData(exact=exact, lower=lower, upper=upper)


def _interval_only(seed: int) -> CensoredData:
    y, _ = _data(seed)
    return CensoredData.interval_censored(y * 0.85, y * 1.2)


def _left_trunc(seed: int, censored: bool) -> CensoredData:
    y, _ = _data(seed)
    rng = np.random.default_rng(seed + 5000)
    tl = y * rng.uniform(0.0, 0.7, size=N)
    tl[rng.uniform(size=N) < 0.3] = -np.inf
    cens = rng.uniform(size=N) < 0.25 if censored else None
    return CensoredData.left_truncated(y, tl, cens)


def _right_trunc(seed: int) -> CensoredData:
    y, _ = _data(seed)
    rng = np.random.default_rng(seed + 6000)
    tu = y * rng.uniform(1.2, 2.0, size=N)
    tu[rng.uniform(size=N) < 0.3] = np.inf
    cd = CensoredData.left_censored(y, rng.uniform(size=N) < 0.2)
    return CensoredData(exact=cd.exact, lower=cd.lower, upper=cd.upper, trunc_upper=tu)


def _two_sided_trunc(seed: int) -> CensoredData:
    y, _ = _data(seed)
    rng = np.random.default_rng(seed + 7000)
    tl = y * rng.uniform(0.2, 0.8, size=N)
    tu = y * rng.uniform(1.2, 2.0, size=N)
    tl[rng.uniform(size=N) < 0.2] = -np.inf
    tu[rng.uniform(size=N) < 0.2] = np.inf
    cd = _interval_mix(seed)
    tl = np.where(np.isfinite(cd.lower), np.minimum(tl, cd.lower), -np.inf)
    tu = np.where(np.isfinite(cd.upper), np.maximum(tu, cd.upper), np.inf)
    return CensoredData(
        exact=cd.exact, lower=cd.lower, upper=cd.upper, trunc_lower=tl, trunc_upper=tu
    )


def cases() -> list[Case]:
    out: list[Case] = []
    dists = ["normal", "logistic", "min_extreme_value", "exponential"]
    for k, dist in enumerate(dists):
        seed = 10 * k
        y, X = _data(seed)
        out += [
            Case(f"{dist}/exact-array", y, CensoringType.NONE, dist, X=X),
            Case(
                f"{dist}/exact-cd-weights0-offset",
                CensoredData.from_exact(y),
                CensoringType.NONE,
                dist,
                X=X,
                weights=_zero_weights(seed),
                offset=_offset(seed),
            ),
            Case(f"{dist}/right", _right(seed), CensoringType.RIGHT, dist, X=X),
            Case(
                f"{dist}/right-weights0",
                _right(seed),
                CensoringType.RIGHT,
                dist,
                X=X,
                weights=_zero_weights(seed),
            ),
            Case(
                f"{dist}/left-offset",
                _left(seed),
                CensoringType.LEFT,
                dist,
                X=X,
                offset=_offset(seed),
            ),
            Case(
                f"{dist}/interval-mix",
                _interval_mix(seed),
                CensoringType.INTERVAL,
                dist,
                X=X,
            ),
            Case(
                f"{dist}/interval-mix-weights0-offset",
                _interval_mix(seed),
                CensoringType.INTERVAL,
                dist,
                X=X,
                weights=_zero_weights(seed),
                offset=_offset(seed),
            ),
            Case(
                f"{dist}/interval-only-noX",
                _interval_only(seed),
                CensoringType.INTERVAL,
                dist,
            ),
            Case(
                f"{dist}/left-trunc",
                _left_trunc(seed, False),
                CensoringType.NONE,
                dist,
                X=X,
            ),
            Case(
                f"{dist}/left-trunc-right-weights0",
                _left_trunc(seed, True),
                CensoringType.RIGHT,
                dist,
                X=X,
                weights=_zero_weights(seed),
            ),
            Case(
                f"{dist}/right-trunc-left",
                _right_trunc(seed),
                CensoringType.LEFT,
                dist,
                X=X,
                offset=_offset(seed),
            ),
            Case(
                f"{dist}/two-sided-trunc-interval",
                _two_sided_trunc(seed),
                CensoringType.INTERVAL,
                dist,
                X=X,
            ),
        ]
        out += [
            Case(
                f"{dist}/exact-scaling",
                y,
                CensoringType.NONE,
                dist,
                X=X,
                scaling=_scaling(X),
            ),
            Case(
                f"{dist}/right-scaling-weights0",
                _right(seed),
                CensoringType.RIGHT,
                dist,
                X=X,
                weights=_zero_weights(seed),
                scaling=_scaling(X),
            ),
            Case(
                f"{dist}/interval-mix-scaling-offset",
                _interval_mix(seed),
                CensoringType.INTERVAL,
                dist,
                X=X,
                offset=_offset(seed),
                scaling=_scaling(X),
            ),
        ]
    # Other solvers on a subset.
    for solver in ("trust-constr", "slsqp"):
        y, X = _data(77)
        out += [
            Case(
                f"{solver}/right-weights0",
                _right(77),
                CensoringType.RIGHT,
                "min_extreme_value",
                X=X,
                weights=_zero_weights(77),
                solver=solver,
            ),
            Case(
                f"{solver}/interval-mix-offset",
                _interval_mix(77),
                CensoringType.INTERVAL,
                "logistic",
                X=X,
                offset=_offset(77),
                solver=solver,
            ),
            Case(
                f"{solver}/left-trunc-right",
                _left_trunc(77, True),
                CensoringType.RIGHT,
                "normal",
                X=X,
                solver=solver,
            ),
            Case(
                f"{solver}/exact-scaling-weights0",
                y,
                CensoringType.NONE,
                "normal",
                X=X,
                weights=_zero_weights(77),
                scaling=_scaling(X),
                solver=solver,
            ),
            Case(
                f"{solver}/exponential-interval",
                _interval_mix(77),
                CensoringType.INTERVAL,
                "exponential",
                X=X,
                solver=solver,
            ),
        ]
    # Laplace kink fits exercise the kink gate and kink-aware polish.
    y, X = _data(91)
    out += [
        Case(
            "laplace/exact-weights0",
            y,
            CensoringType.NONE,
            "laplace",
            X=X,
            weights=_zero_weights(91),
        ),
        Case("laplace/right", _right(91), CensoringType.RIGHT, "laplace", X=X),
        Case(
            "laplace/trust-constr-exact",
            y,
            CensoringType.NONE,
            "laplace",
            X=X,
            solver="trust-constr",
        ),
    ]
    # Fixed coefficients (pins) and a lower bound.
    out += [
        Case(
            "pins/right",
            _right(5),
            CensoringType.RIGHT,
            "normal",
            X=_data(5)[1],
            extra={"fixed_params": {5: 0.1}},
        ),
    ]
    return out


def _record(case: Case) -> dict[str, NDArray[Any]]:
    basis = BernsteinBasis(order=case.order, support=_support(case.y))
    cfg = OptimizerConfig(solver=case.solver, random_state=0, **case.extra)
    kw: dict[str, Any] = dict(
        weights=case.weights, offset=case.offset, scaling=case.scaling
    )
    try:
        res = optimize(basis, case.y, case.X, case.censoring, cfg, case.dist, **kw)
    except Exception as exc:  # recorded, compared as text
        return {"error": np.array(f"{type(exc).__name__}: {exc}")}
    out: dict[str, NDArray[Any]] = {
        "theta": np.asarray(res.theta),
        "log_likelihood": np.array(res.log_likelihood),
        "converged": np.array(res.converged),
        "verdict": np.array(str((res.verification or {}).get("verdict"))),
        "verification": np.array(repr(res.verification)),
        "solver": np.array(str(res.solver)),
        "message": np.array(str(res.solver_message)),
        "n_iter": np.array(res.n_iter),
        "search": np.array(repr(res.search)),
    }
    theta = np.asarray(res.theta)
    for key, fn in (
        (
            "nll_grad",
            lambda: negative_log_likelihood(
                theta, basis, case.y, case.X, case.censoring, True, case.dist, **kw
            ),
        ),
        (
            "hessian",
            lambda: hessian(
                theta, basis, case.y, case.X, case.censoring, case.dist, **kw
            ),
        ),
        (
            "scores",
            lambda: score_matrix(
                theta, basis, case.y, case.X, case.censoring, case.dist, **kw
            ),
        ),
    ):
        try:
            value = fn()
        except Exception as exc:
            out[f"{key}_error"] = np.array(f"{type(exc).__name__}: {exc}")
            continue
        if key == "nll_grad":
            nll, grad = value
            out["nll"] = np.array(nll)
            out["grad"] = np.asarray(grad)
        else:
            out[key] = np.asarray(value)
    return out


def _model_cases() -> dict[str, dict[str, NDArray[Any]]]:
    """Model fits: eager Hessian, ``vcov``, scores and profile ``confint``."""
    from mltpy.tram import Coxph

    out: dict[str, dict[str, NDArray[Any]]] = {}
    y, X = _data(123)
    for name, data, w in (
        ("model/coxph-right-weights0", _right(123), _zero_weights(123)),
        ("model/coxph-left-trunc-right", _left_trunc(123, True), None),
    ):
        model = Coxph(order=5, support=_support(data)).fit(data, X, weights=w)
        rec: dict[str, NDArray[Any]] = {
            "theta": np.asarray(model.theta_),
            "loglik": np.array(model.result_.log_likelihood),
            "verification": np.array(repr(model.result_.verification)),
            "vcov": np.asarray(model.vcov()),
            "estfun": np.asarray(model.estfun()),
        }
        try:
            rec["profile"] = np.asarray(model.confint(type="profile"))
        except Exception as exc:
            rec["profile_error"] = np.array(f"{type(exc).__name__}: {exc}")
        out[name] = rec
    # Polr: OrdinalBasis on the interval path, with weights and an offset.
    from mltpy.tram import Polr

    rng = np.random.default_rng(321)
    latent = X @ np.array([0.8, -0.5]) + rng.logistic(size=N)
    labels = np.digitize(latent, [-1.0, 0.0, 1.2])
    polr = Polr(distribution="logistic").fit(
        labels, X, weights=_zero_weights(321), offset=_offset(321)
    )
    out["model/polr-weights0-offset"] = {
        "theta": np.asarray(polr.theta_),
        "loglik": np.array(polr.result_.log_likelihood),
        "verification": np.array(repr(polr.result_.verification)),
        "vcov": np.asarray(polr.vcov()),
        "profile": np.asarray(polr.confint(type="profile")),
    }
    return out


def main(path: str) -> None:
    import mltpy

    print(f"mltpy from {mltpy.__file__}", file=sys.stderr)
    warnings.simplefilter("ignore")
    arrays: dict[str, NDArray[Any]] = {}
    for case in cases():
        for key, value in _record(case).items():
            arrays[f"{case.name}::{key}"] = value
    for name, rec in _model_cases().items():
        for key, value in rec.items():
            arrays[f"{name}::{key}"] = value
    np.savez(path, **arrays)


if __name__ == "__main__":
    main(sys.argv[1])
