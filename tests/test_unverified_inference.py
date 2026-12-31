"""Inference on an unverified fit warns once per call (#229).

An *unverified fit* is a usable candidate whose final certificate is
``rejected`` or ``inconclusive``, so ``result_.converged`` is ``False``.
:meth:`~mltpy.model.ConditionalTransformationModel.fit` warns once; every
public inference entry point then warns once more per call, naming the verdict
and reason, and returns exactly what it returned before. Calls between the
entry points stay silent, and so do the tram and ``Polr`` summaries, which
already print ``Converged: No``.

``ConvergenceWarning`` is ignored suite-wide (``pyproject.toml``), so every
check here records warnings under ``simplefilter("always")``.
"""

from __future__ import annotations

import copy
import dataclasses
import pathlib
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from mltpy import (
    MLT,
    CensoredData,
    ConvergenceWarning,
    OptimizerConfig,
    Polr,
    optimizer,
)
from mltpy._profile import _PROFILE_BETTER_TOL
from mltpy.tram import BoxCox

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"
SOLVERS = ["auglag", "slsqp", "trust-constr"]
REASONS = {
    "rejected": "first-order gates fail at every activity threshold",
    "inconclusive": "active rows are rank deficient at every activity threshold",
}

# Each public entry point, the method name its warning text carries
# (``None`` = the profile text) and the call itself.
ENTRY_POINTS: dict[str, tuple[str | None, Callable[[Any], Any]]] = {
    "vcov": ("vcov", lambda m: m.vcov()),
    "standard_errors": ("standard_errors", lambda m: m.standard_errors()),
    "sandwich_vcov": ("sandwich_vcov", lambda m: m.sandwich_vcov()),
    "sandwich_se": ("sandwich_se", lambda m: m.sandwich_se()),
    "wald_test": ("wald_test", lambda m: m.wald_test(np.eye(6)[5:])),
    "wald_test_sandwich": (
        "wald_test",
        lambda m: m.wald_test(np.eye(6)[5:], vcov="sandwich"),
    ),
    "confint": ("confint", lambda m: m.confint()),
    "confint_profile": (None, lambda m: m.confint(type="profile", parm=[5])),
    "confband": (
        "confband",
        lambda m: m.confband(np.linspace(0.5, 3.0, 7), X=np.array([0.3])),
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _record(call: Callable[[], Any]) -> tuple[Any, list[warnings.WarningMessage]]:
    """Run ``call`` and return its value and every ConvergenceWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, [w for w in caught if issubclass(w.category, ConvergenceWarning)]


def _unverified(model: Any, verdict: str | None, reason: str | None) -> Any:
    """Copy of ``model`` whose final certificate is ``verdict`` (``None``: missing)."""
    out = copy.deepcopy(model)
    evidence = None if verdict is None else {"verdict": verdict, "reason": reason}
    out.result_ = dataclasses.replace(
        out.result_, converged=False, verification=evidence
    )
    return out


def _assert_same(a: Any, b: Any) -> None:
    """Bit-identical arrays, or equal dataclass results."""
    if isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def _r_boxcox() -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """The R-parity BoxCox(y ~ x) data of ``tests/test_confidence.py``."""
    paths = [REF_DIR / f"vcov_boxcox_{s}.txt" for s in ("y", "x", "support")]
    if not all(p.exists() for p in paths):
        pytest.skip("vcov_boxcox_* not generated: run reference/generate_reference.R")
    y = np.loadtxt(paths[0])
    x = np.loadtxt(paths[1]).reshape(-1, 1)
    a, b = np.loadtxt(paths[2])
    return y, x, (float(a), float(b))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=SOLVERS)
def verified(request: pytest.FixtureRequest) -> BoxCox:
    """A verified BoxCox(y ~ x) fit (5 baseline coefficients + β) per solver."""
    rng = np.random.default_rng(229)
    n = 120
    x = rng.normal(size=n)
    y = np.exp(0.5 * x + 0.6 * rng.normal(size=n))
    model = BoxCox(
        order=4,
        support=(float(y.min() - 0.05), float(y.max() + 0.05)),
        optimizer_config=OptimizerConfig(solver=request.param, random_state=0),
    )
    model.fit(y, X=x[:, None])
    assert model.result_.converged
    return model


@dataclasses.dataclass(frozen=True)
class SimpleWitness:
    y: CensoredData
    offset: np.ndarray

    def fit(self, **config: Any) -> MLT:
        """Fit from the linear start, as before ADR 0013.

        From the data-driven start auglag verifies the lower basin, whose
        Hessian is positive definite. Without a data-driven start the fit
        takes its documented fallback, the linear start and ADR 0007's
        search set, which reproduces the fits these tests were written for.
        """
        model = MLT(
            order=4, support=(0.0, 1.0), optimizer_config=OptimizerConfig(**config)
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(optimizer, "_data_driven_start", lambda *a, **k: None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(self.y, offset=self.offset)
        return model


@pytest.fixture(scope="module")
def witness() -> SimpleWitness:
    """``features_27_s1``, the auglag truncated witness (``test_optimizer_search``).

    Covariate-free, two-sided truncation at ``[0.01, 0.99]``, offset 0.3,
    normal link, Bernstein order 4. From the linear start, ``polish=False``
    reproduces the ``rejected`` auglag fit measured at ``e28cd2b``; with the
    per-attempt polish (ADR 0008) the fit verifies its shallow basin instead.
    """
    rng = np.random.default_rng(1)
    n = 100
    X = rng.normal(size=(n, 2)) * 0.5
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
    y = 0.05 + 0.9 * latent
    data = CensoredData(
        exact=y.copy(),
        lower=y.copy(),
        upper=y.copy(),
        trunc_lower=np.full(n, 0.01),
        trunc_upper=np.full(n, 0.99),
    )
    return SimpleWitness(data, np.full(n, 0.3))


@pytest.fixture(scope="module")
def rejected_witness(witness: SimpleWitness) -> MLT:
    """The witness fitted by auglag without the polish: ``rejected``."""
    model = witness.fit(solver="auglag", polish=False)
    evidence = model.result_.verification
    assert not model.result_.converged and evidence["verdict"] == "rejected"
    return model


# ---------------------------------------------------------------------------
# One warning per public call, values unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verdict", ["rejected", "inconclusive"])
@pytest.mark.parametrize("entry", list(ENTRY_POINTS))
def test_entry_point_warns_once_with_verdict_and_unchanged_value(
    verified: BoxCox, entry: str, verdict: str
) -> None:
    method, call = ENTRY_POINTS[entry]
    expected, silent = _record(lambda: call(verified))
    assert silent == []

    model = _unverified(verified, verdict, REASONS[verdict])
    value, caught = _record(lambda: call(model))

    assert len(caught) == 1
    text = str(caught[0].message)
    assert text.startswith(
        f"theta_ is an unverified fit (verdict '{verdict}': {REASONS[verdict]})."
    )
    if method is None:
        assert "Profile intervals use its log-likelihood as the reference" in text
    else:
        assert f"`{method}` treats it as the maximum likelihood estimate" in text
    # stacklevel points at the caller, not at mltpy internals.
    assert caught[0].filename == __file__
    _assert_same(value, expected)


def test_missing_certificate_is_named(verified: BoxCox) -> None:
    """``converged=False`` without a certificate still warns, naming it missing."""
    model = _unverified(verified, None, None)
    _, caught = _record(model.vcov)
    assert len(caught) == 1
    assert "(verdict None: missing)" in str(caught[0].message)


def test_converged_flag_decides(verified: BoxCox) -> None:
    """The condition is ``result_.converged``; the certificate only names it."""
    model = copy.deepcopy(verified)
    model.result_ = dataclasses.replace(
        model.result_, verification={"verdict": "rejected", "reason": "stale"}
    )
    _, caught = _record(model.confint)
    assert caught == []


@pytest.mark.parametrize("kind", ["tram", "polr"])
def test_summary_adds_no_warning(kind: str) -> None:
    """The tram and Polr summaries print ``Converged: No`` and stay silent,
    though their coefficient tables need standard errors."""
    rng = np.random.default_rng(2290)
    x = rng.normal(size=150)
    if kind == "tram":
        y = np.exp(0.5 * x + 0.6 * rng.normal(size=150))
        support = (float(y.min() - 0.05), float(y.max() + 0.05))
        fitted: Any = BoxCox(order=4, support=support)
        fitted.fit(y, X=x[:, None])
    else:
        y = np.digitize(x + rng.logistic(size=150), [-1.0, 0.0, 1.0])
        fitted = Polr().fit(y, X=x[:, None])
    model = _unverified(fitted, "rejected", REASONS["rejected"])
    text, caught = _record(model.summary)
    assert caught == []
    assert "Converged:    No" in text
    assert "Std. Error" in text


# ---------------------------------------------------------------------------
# The non-positive-definite vcov error names the verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.standard_errors(),
        lambda m: m.confint(),
    ],
    ids=["standard_errors", "confint"],
)
def test_witness_non_pd_error_names_verdict(rejected_witness: MLT, call: Any) -> None:
    """On the rejected auglag witness ``vcov()`` is not positive definite:
    standard errors and Wald intervals raise after one warning, and the
    error names the verdict and reason. Profile intervals no longer inherit
    the refusal (ADR 0014, Decision 11), so their case was removed."""
    model = rejected_witness
    evidence = model.result_.verification
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="not positive definite") as excinfo:
            call(model)
    text = str(excinfo.value)
    assert (
        f"theta_ is an unverified fit (verdict 'rejected': {evidence['reason']})"
        in (text)
    )
    assert len([w for w in caught if w.category is ConvergenceWarning]) == 1


def test_verified_non_pd_error_cites_r(witness: SimpleWitness) -> None:
    """The polished auglag witness verifies a constrained basin whose Hessian
    is indefinite: the error says so and cites R's refusal instead of
    suggesting a saddle point (ADR 0014, Decision 6), and nothing warns."""
    model = witness.fit(solver="auglag")
    assert model.result_.converged
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="verified constrained optimum") as exc:
            model.standard_errors()
    assert "saddle" not in str(exc.value)
    assert '"Hessian is not invertible"' in str(exc.value)
    assert [w for w in caught if w.category is ConvergenceWarning] == []


# ---------------------------------------------------------------------------
# Profile intervals on an unverified fit are conservative
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("j", [2, 5])
def test_profile_interval_on_unverified_fit_contains_verified_interval(j: int) -> None:
    """θ̂ ← a verified pinned refit at θ̂_j + δ, marked unverified. Its
    log-likelihood lies below the maximum ℓ* by less than the better-solution
    tolerance, so the interval for j uses a lower reference: it contains the
    verified interval, and the call warns once and does not raise."""
    y, x, support = _r_boxcox()
    fitted = BoxCox(support=support, order=4).fit(y, X=x)
    verified_ci = fitted.confint(type="profile", parm=[j])

    tol = _PROFILE_BETTER_TOL * float(fitted.n_obs_)
    # The profile is ≈ quadratic: δ = se·sqrt(tol/2) puts ℓ* − ℓ̂ near tol/4.
    v = float(fitted.theta_[j] + fitted.standard_errors()[j] * np.sqrt(0.5 * tol))
    pinned = BoxCox(
        support=support, order=4, optimizer_config=OptimizerConfig(fixed_params={j: v})
    ).fit(y, X=x)
    assert pinned.result_.converged
    gap = fitted.result_.log_likelihood - pinned.result_.log_likelihood
    assert 0.0 < gap < tol

    model = _unverified(fitted, "rejected", REASONS["rejected"])
    model.theta_ = pinned.theta_.copy()
    model.hessian_ = pinned.hessian_.copy()
    model.result_ = dataclasses.replace(
        model.result_,
        theta=pinned.theta_.copy(),
        log_likelihood=pinned.result_.log_likelihood,
    )
    ci, caught = _record(lambda: model.confint(type="profile", parm=[j]))

    assert len(caught) == 1
    assert "may be wider than at a verified maximum" in str(caught[0].message)
    # Wider on both sides, by far more than brentq's xtol (1e-6).
    assert ci[0, 0] < verified_ci[0, 0] - 1e-5
    assert ci[0, 1] > verified_ci[0, 1] + 1e-5
