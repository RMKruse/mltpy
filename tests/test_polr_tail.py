"""Ordinal upper-tail records and instrumented solver trajectories (audit 183)."""

from itertools import product
from pathlib import Path
from typing import Literal, cast

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_interval_tail import LikelihoodArgs, latent

import mltpy.likelihood as L
from mltpy import OptimizerConfig, OrderedVariable, OrdinalBasis, Polr
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import BaseDistribution
from mltpy.variables import CensoringType


@pytest.mark.parametrize("link", ["normal", "logistic", "min_extreme_value"])
@pytest.mark.parametrize("K", [2, 3, 5])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ordinal_corpus(link: str, K: int, seed: int) -> None:
    """The audit's 720 in-domain records, including all 144 F1 failures."""
    threshold = {
        "normal": 4.75,
        "logistic": 13.8,
        "min_extreme_value": 2.63,
    }
    for cov, off, wts in product([False, True], repeat=3):
        rng = np.random.default_rng(1831 + 7 * seed + K)
        n = 200
        X = rng.normal(size=(n, 2)) * 0.7 if cov else None
        beta = np.array([0.8, -0.5]) if cov else np.empty(0)
        cut = (
            np.linspace(-1.5, 0.8, K - 1)
            if link == "min_extreme_value"
            else np.linspace(-1.0, 1.0, K - 1)
        )
        offset = rng.normal(size=n) * 0.2 if off else None
        eta = np.zeros(n) if X is None else X @ beta
        if offset is not None:
            eta += offset
        z = latent(rng, link, n)
        level = 1 + np.sum(cut[None, :] + eta[:, None] < z[:, None], axis=1)
        level[:K] = np.arange(1, K + 1)
        weights = rng.uniform(0.2, 3.0, n) if wts else None
        d = O.OrdinalDesign(link, K, level, X, offset, weights)
        _, cd = OrderedVariable.from_labels(level, tuple(range(1, K + 1)))
        # OrdinalBasis implements the same structural basis API as BernsteinBasis.
        basis = cast(BernsteinBasis, OrdinalBasis(K=K))
        for point in (
            ["true", "perturbed"]
            if K == 2
            else ["true", "perturbed", "upper_tail", "lower_tail"]
        ):
            theta = np.concatenate([cut, beta])
            if point == "perturbed":
                theta += np.random.default_rng(183).normal(scale=0.1, size=len(theta))
                theta[: K - 1] = np.sort(theta[: K - 1])
            elif point.endswith("tail"):
                lo, hi = d.ends(theta)
                both = np.isfinite(lo) & np.isfinite(hi)
                shift = (
                    threshold[link] + 1.5 - np.max(lo[both])
                    if point == "upper_tail"
                    else -(threshold[link] + 1.5) - np.min(hi[both])
                )
                theta[: K - 1] += shift
            kwargs = LikelihoodArgs(
                X=X,
                censoring=CensoringType.INTERVAL,
                base_distribution=cast(BaseDistribution, link),
                offset=offset,
                weights=weights,
            )
            result = L.negative_log_likelihood(
                theta, basis, cd, gradient=True, **kwargs
            )
            assert isinstance(result, tuple)
            value, g = result
            assert_allclose(value / d.W, d.F(theta), rtol=0, atol=1e-9)
            assert_allclose(
                g / d.W, O.grad_complex_step(d.F, theta), rtol=1e-6, atol=1e-7
            )
            assert_allclose(
                L.hessian(theta, basis, cd, **kwargs) / d.W,
                O.hess_cs_richardson(d.F, theta),
                rtol=1e-5,
                atol=1e-6,
            )
            scores = L.score_matrix(theta, basis, cd, **kwargs)
            expected_scores = np.empty_like(scores)
            for j in range(len(theta)):
                perturbed = theta.astype(complex)
                perturbed[j] += 1e-30j
                expected_scores[:, j] = np.imag(d.rows(perturbed)) / 1e-30
            if weights is not None:
                expected_scores *= weights[:, None]
            assert_allclose(scores / d.W, expected_scores / d.W, rtol=1e-6, atol=1e-7)
            assert_allclose(scores.sum(axis=0) / d.W, -g / d.W, rtol=1e-12, atol=1e-9)
            lo, hi = d.ends(theta)
            assert_allclose(
                L._log_diff_ndtr(
                    np.asarray(lo, dtype=float),
                    np.asarray(hi, dtype=float),
                    L._get_dist(link),
                ),
                d.rows(theta),
                rtol=0,
                atol=1e-9,
            )
            assert_allclose(
                L.intercept_score(theta, basis, cd, **kwargs),
                scores[:, : K - 1].sum(axis=1),
                rtol=1e-12,
                atol=1e-9,
            )


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
@pytest.mark.parametrize("link", ["normal", "logistic", "min_extreme_value"])
@pytest.mark.parametrize(
    "generator",
    ["fixture", "synthetic", "normal", "logistic", "min_extreme_value", "cauchy"],
)
def test_instrumented_polr(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    solver: Literal["auglag", "slsqp", "trust-constr"],
    link: Literal["normal", "logistic", "min_extreme_value"],
    generator: str,
) -> None:
    """Monitor every log-difference call on the corpus's practice designs."""
    if generator == "fixture":
        ref = Path(__file__).resolve().parents[1] / "reference"
        y = np.array((ref / "polr_y.txt").read_text().split())
        X = np.loadtxt(ref / "polr_X.txt").reshape(len(y), -1)
        levels: tuple[str | int, ...] = ("low", "mid", "high")
    elif generator == "synthetic":
        rng = np.random.default_rng(0)
        y = rng.choice(np.array(("a", "b", "c", "d")), 300, p=(0.2, 0.3, 0.3, 0.2))
        X = rng.standard_normal((300, 2))
        levels = ("a", "b", "c", "d")
    else:
        rng = np.random.default_rng(189)
        X = rng.normal(size=(1000, 2))
        scale = {"normal": 2.5, "cauchy": 1.5}.get(generator, 2.0)
        beta = np.array([1.0, -0.6]) * scale
        cut = np.linspace(-2.0, 2.0, 5)
        z = latent(rng, generator, 1000)
        y = 1 + np.sum(cut[None, :] + (X @ beta)[:, None] < z[:, None], axis=1)
        levels = tuple(range(1, 7))
    original = L._log_diff_ndtr
    calls = 0
    upper_rows = 0
    invalid_rows = 0
    max_error = 0.0

    def monitored(a: O.Arr, b: O.Arr, dist: L.DistOps = L._NORM_OPS) -> O.Arr:
        nonlocal calls, upper_rows, invalid_rows, max_error
        value = original(a, b, dist)
        calls += 1
        upper_rows += int(np.count_nonzero((a >= 0) & (b > a)))
        ref_value = O.interval_reference(a, b, link)
        # A clipped trial can have equal endpoints: compare the log-zero
        # limit explicitly rather than dropping non-finite reference rows.
        ref_value = np.where(a == b, -np.inf, ref_value)
        valid = b >= a
        invalid_rows += int(np.count_nonzero(~valid))
        assert np.all(np.isnan(value[~valid]))  # Infeasible trial cutpoints.
        assert_allclose(
            value[valid], ref_value[valid], rtol=0, atol=1e-9, equal_nan=False
        )
        finite = valid & np.isfinite(ref_value)
        if finite.any():
            max_error = max(
                max_error, float(np.max(np.abs(value[finite] - ref_value[finite])))
            )
        return value

    monkeypatch.setattr(L, "_log_diff_ndtr", monitored)
    model = Polr(
        levels=levels,
        distribution=link,
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),
    ).fit(y, X)
    assert model.theta_ is not None
    assert np.all(np.isfinite(model.theta_))
    assert calls > 0
    if generator != "fixture":
        assert upper_rows > 0
    request.node.user_properties.extend(
        [
            ("calls", calls),
            ("upper_rows", upper_rows),
            ("invalid_trial_rows", invalid_rows),
            ("max_error", max_error),
        ]
    )
