"""R parity for ``Coxph(scaling=X_s)`` — issue #74.

End-to-end coverage of the ``tram::Coxph(Surv(y, event) ~ x_d | x_s, data,
support, order)`` convenience surface: the kwarg must thread through to the
scaled-baseline likelihood (#71) and the scaled-predict path (#72) without
callers having to reach for :class:`mltpy.MLT` directly.

Reference data lives in ``reference/scaling_coxph_*`` and is produced by
``reference/generate_reference.R``.

Sign conventions:

* ``tram::Coxph`` uses ``negative = FALSE`` (so ``h + X·β``).  mltpy
  parametrises ``h + X·β`` identically, so β is sign-aligned across the
  two parameterisations.
* γ is sign-aligned across the two parameterisations (ADR 0002, Decision 5).
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pytest
from _fit_rows import shift_rows

from mltpy import CompetingSolutionsWarning
from mltpy.optimizer import OptimizerConfig
from mltpy.tram import Coxph
from mltpy.variables import CensoredData

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"

# The default auglag fit (``random_state=0``) at ``de56abe``, before the polish
# moved into each attempt (#228): three failure retries, then the active-set
# polish of attempt 3. Frozen to show that #228 keeps the fitted point.
THETA_BEFORE_228 = np.array(
    [
        -2.3704481028393087,
        1.2951185498334044,
        1.2951185498334044,
        1.2951185498334044,
        1.2951185498334044,
        1.797168671659466,
        0.3554045313055865,
        -0.19095259669865422,
    ]
)
LOGLIK_BEFORE_228 = -184.19616713373057


_FIT_FILES = [
    "scaling_coxph_y.txt",
    "scaling_coxph_event.txt",
    "scaling_coxph_x_d.txt",
    "scaling_coxph_x_s.txt",
    "scaling_coxph_support.txt",
    "scaling_coxph_theta.txt",
    "scaling_coxph_loglik.txt",
]


def _load(name: str) -> np.ndarray:
    return np.loadtxt(REF_DIR / name)


def _maybe_skip(files: list[str]) -> None:
    if not all((REF_DIR / f).exists() for f in files):
        pytest.skip(
            "scaling_coxph_* reference files not yet generated — "
            "run Rscript reference/generate_reference.R"
        )


@pytest.fixture(scope="module")
def coxph_scaling_ref() -> dict:
    _maybe_skip(_FIT_FILES)
    y = _load("scaling_coxph_y.txt")
    event = _load("scaling_coxph_event.txt").astype(bool)
    x_d = _load("scaling_coxph_x_d.txt").reshape(-1, 1)
    x_s = _load("scaling_coxph_x_s.txt").reshape(-1, 1)
    support = tuple(_load("scaling_coxph_support.txt"))
    theta_full = _load("scaling_coxph_theta.txt")
    ll = float(_load("scaling_coxph_loglik.txt"))
    q_d = x_d.shape[1]
    q_s = x_s.shape[1]
    p = len(theta_full) - q_d - q_s
    return {
        "y": y,
        "event": event,
        "x_d": x_d,
        "x_s": x_s,
        "support": (float(support[0]), float(support[1])),
        "p": p,
        "q_d": q_d,
        "q_s": q_s,
        "theta_b": theta_full[:p],
        "beta_r": theta_full[p : p + q_d],
        "gamma_r": theta_full[p + q_d :],
        "log_likelihood": ll,
    }


@pytest.fixture(scope="module")
def fitted_coxph(coxph_scaling_ref: dict) -> Coxph:
    p = coxph_scaling_ref["p"]
    model = Coxph(
        support=coxph_scaling_ref["support"],
        order=p - 1,
        scaling=coxph_scaling_ref["x_s"],
        optimizer_config=OptimizerConfig(solver="slsqp", random_state=0),
    )
    cd = CensoredData.right_censored(
        coxph_scaling_ref["y"], ~coxph_scaling_ref["event"]
    )
    model.fit(cd, X=coxph_scaling_ref["x_d"])
    assert model.result_.converged
    return model


def test_default_coxph_seed_zero_is_verified_after_polish(
    coxph_scaling_ref: dict, fitted_coxph: Coxph
) -> None:
    """auglag stalls on its active set; the active-set polish completes it.

    Raw auglag (``polish=False``) stalls unverified. Where it stops depends on
    gradient rounding: until #221 at slack 5e-5 off the active set, failing
    every activity threshold (stationarity 2.4e-2, rejected); since the scaled
    gradient became ``Bᵀ(f ∘ w)`` at slack 1e-7, passing two of three
    (inconclusive). From that point the polish (ADR 0008) reaches the verified
    optimum that SLSQP and trust-constr find; until #177 the default fit
    stayed unverified.
    """
    ref = coxph_scaling_ref
    data = CensoredData.right_censored(ref["y"], ~ref["event"])
    fits = {}
    for polish in (False, True):
        model = Coxph(
            support=ref["support"],
            order=ref["p"] - 1,
            scaling=ref["x_s"],
            optimizer_config=OptimizerConfig(random_state=0, polish=polish),
        )
        model.fit(data, X=ref["x_d"])
        fits[polish] = model.result_
    raw, polished = fits[False], fits[True]
    assert not raw.converged
    assert raw.verification["verdict"] in ("rejected", "inconclusive")
    assert "stalled" in raw.solver_message
    assert polished.converged and polished.raw_success is False
    assert "stalled" in polished.solver_message
    assert "active-set polish" in polished.solver_message
    # The polish runs inside each attempt (#228), so attempt 1 is verified
    # and no failure retry runs. Before #228 all 3 retries ran, and the
    # polish of attempt 3 returned the same point (THETA_BEFORE_228).
    assert polished.n_restarts == 0
    np.testing.assert_allclose(polished.theta, THETA_BEFORE_228, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(
        polished.log_likelihood, LOGLIK_BEFORE_228, rtol=1e-12, atol=0.0
    )
    reference = fitted_coxph.result_
    np.testing.assert_allclose(
        polished.log_likelihood, reference.log_likelihood, rtol=1e-10
    )
    np.testing.assert_allclose(polished.theta, reference.theta, rtol=1e-4, atol=1e-5)


def test_default_coxph_search_records_polished_candidates(
    coxph_scaling_ref: dict,
) -> None:
    """With K = 5 every start is judged after its polish (#228).

    Raw auglag stalls at stationarity 2.4e-2 from the package start; its
    polish verifies it. All five starts reach one verified objective, which
    the search records hold, so no CompetingSolutionsWarning is raised.
    """
    ref = coxph_scaling_ref
    data = CensoredData.right_censored(ref["y"], ~ref["event"])
    model = Coxph(
        support=ref["support"],
        order=ref["p"] - 1,
        scaling=ref["x_s"],
        optimizer_config=OptimizerConfig(search_budget=5, random_state=0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompetingSolutionsWarning)
        model.fit(data, X=ref["x_d"])
    result = model.result_
    search = result.search
    assert result.converged and result.n_restarts == 0
    assert search.statuses == ("verified",) * 5
    assert search.distinct_verified_objectives == 1
    assert -result.log_likelihood == min(search.objectives)
    np.testing.assert_allclose(
        search.objectives, -LOGLIK_BEFORE_228, rtol=1e-9, atol=0.0
    )


@pytest.mark.parametrize("constant", [0.0, 1e6, -1e6])
def test_audit_nonstationary_cox_stall_is_rejected(
    coxph_scaling_ref, constant, monkeypatch
):
    """Freeze the audit's 0.0242-stationarity witness, including its slack rows."""
    from scipy.optimize import OptimizeResult

    from mltpy._auglag import auglag_minimize
    from mltpy.basis import BernsteinBasis
    from mltpy.likelihood import negative_log_likelihood
    from mltpy.variables import CensoringType

    ref = coxph_scaling_ref
    # Audit solver correctness and convergence reporting, finding 4:
    # https://github.com/RMKruse/mltpy/issues/174#issuecomment-6564406063
    theta = np.array(
        [
            -2.3704376377759138,
            1.295088893445682,
            1.2951156973802291,
            1.295152216566744,
            1.295175495959272,
            1.7971797865718075,
            0.35540846280500976,
            -0.19095624660048702,
        ]
    )
    basis = BernsteinBasis(ref["p"] - 1, ref["support"])
    y = CensoredData.right_censored(ref["y"], ~ref["event"])

    def objective(t):
        value, grad = negative_log_likelihood(
            t,
            basis,
            y,
            ref["x_d"],
            CensoringType.RIGHT,
            gradient=True,
            base_distribution="min_extreme_value",
            scaling=ref["x_s"],
            weights=np.full(len(ref["y"]), 1.0 / len(ref["y"])),
        )
        return value + constant, grad

    # The fit's rows: monotonicity, with β and γ free.
    cm = shift_rows(ref["p"], total_params=len(theta)).matrices
    assert np.min(cm.A_ineq @ theta - cm.b_ineq) > 1e-6
    assert np.max(np.abs(objective(theta)[1])) == pytest.approx(0.0242477144677)
    monkeypatch.setattr(
        "mltpy._auglag.minimize",
        lambda fun, x, **kwargs: OptimizeResult(x=x.copy(), nit=0, success=True),
    )
    result = auglag_minimize(
        objective,
        theta,
        A_ineq=cm.A_ineq,
        b_ineq=cm.b_ineq,
        C_eq=cm.C_eq,
        d_eq=cm.d_eq,
    )
    assert not result.converged
    assert "stalled" in result.message
    np.testing.assert_array_equal(result.theta, theta)


def test_coxph_accepts_scaling_kwarg(coxph_scaling_ref: dict) -> None:
    """Coxph(support=..., scaling=X_s).fit(cd, X=X_d) runs without raising."""
    p = coxph_scaling_ref["p"]
    model = Coxph(
        support=coxph_scaling_ref["support"],
        order=p - 1,
        scaling=coxph_scaling_ref["x_s"],
    )
    cd = CensoredData.right_censored(
        coxph_scaling_ref["y"], ~coxph_scaling_ref["event"]
    )
    model.fit(cd, X=coxph_scaling_ref["x_d"])
    assert model.is_fitted_
    assert model.theta_ is not None
    assert model.theta_.shape == (
        coxph_scaling_ref["p"] + coxph_scaling_ref["q_d"] + coxph_scaling_ref["q_s"],
    )


def test_coxph_theta_beta_gamma_match_R(
    fitted_coxph: Coxph, coxph_scaling_ref: dict
) -> None:
    """Fitted θ_b, β, γ match R at rtol=1e-4/atol=1e-5 (right-censored fit)."""
    p = coxph_scaling_ref["p"]
    q_d = coxph_scaling_ref["q_d"]
    assert fitted_coxph.theta_ is not None
    theta_b = fitted_coxph.theta_[:p]
    beta = fitted_coxph.theta_[p : p + q_d]
    gamma = fitted_coxph.theta_[p + q_d :]

    np.testing.assert_allclose(
        theta_b, coxph_scaling_ref["theta_b"], rtol=1e-4, atol=1e-5
    )
    # tram::Coxph uses negative=FALSE; β sign-aligned with mltpy.
    np.testing.assert_allclose(beta, coxph_scaling_ref["beta_r"], rtol=1e-4, atol=1e-5)
    # γ is sign-aligned across the two parameterisations.
    np.testing.assert_allclose(
        gamma, coxph_scaling_ref["gamma_r"], rtol=1e-4, atol=1e-5
    )


def test_coxph_log_likelihood_matches_R(
    fitted_coxph: Coxph, coxph_scaling_ref: dict
) -> None:
    """log-lik at the fitted parameters matches R at rtol=1e-6."""
    assert fitted_coxph.result_ is not None
    np.testing.assert_allclose(
        fitted_coxph.result_.log_likelihood,
        coxph_scaling_ref["log_likelihood"],
        rtol=1e-6,
        atol=1e-7,
    )


def test_coxph_gamma_property(fitted_coxph: Coxph, coxph_scaling_ref: dict) -> None:
    """``gamma_`` returns the γ block (sign-aligned with R)."""
    np.testing.assert_allclose(
        fitted_coxph.gamma_, coxph_scaling_ref["gamma_r"], rtol=1e-4, atol=1e-5
    )


def test_coxph_feature_names_scaling_default(fitted_coxph: Coxph) -> None:
    """``feature_names_scaling_`` falls back to ``X1, X2, ...`` for ndarray input."""
    assert fitted_coxph.feature_names_scaling_ == ["X1"]


def test_coxph_feature_names_scaling_from_dataframe(
    coxph_scaling_ref: dict,
) -> None:
    """A pandas DataFrame's column names propagate to ``feature_names_scaling_``."""
    pd = pytest.importorskip("pandas")
    p = coxph_scaling_ref["p"]
    x_s_df = pd.DataFrame(coxph_scaling_ref["x_s"], columns=["het_x"])
    model = Coxph(
        support=coxph_scaling_ref["support"],
        order=p - 1,
        scaling=x_s_df,
    )
    cd = CensoredData.right_censored(
        coxph_scaling_ref["y"], ~coxph_scaling_ref["event"]
    )
    model.fit(cd, X=coxph_scaling_ref["x_d"])
    assert model.feature_names_scaling_ == ["het_x"]


def test_coxph_gamma_raises_without_scaling(coxph_scaling_ref: dict) -> None:
    """Accessing ``gamma_`` on a non-scaling fit raises ValueError."""
    p = coxph_scaling_ref["p"]
    model = Coxph(support=coxph_scaling_ref["support"], order=p - 1)
    cd = CensoredData.right_censored(
        coxph_scaling_ref["y"], ~coxph_scaling_ref["event"]
    )
    model.fit(cd, X=coxph_scaling_ref["x_d"])
    with pytest.raises(ValueError, match="scaling="):
        _ = model.gamma_
    with pytest.raises(ValueError, match="scaling="):
        _ = model.feature_names_scaling_


def test_coxph_survival_demonstrates_non_PH(
    fitted_coxph: Coxph, coxph_scaling_ref: dict
) -> None:
    """``survival()`` at distinct ``x_s`` values diverges from the PH baseline.

    With ``scaling=x_s``, the conditional survival curves cannot be uniformly
    rescaled copies of one another — the hazard ratio between two ``x_s``
    values varies with ``t``.  We verify this by comparing the log-survival
    ratio ``log S(t | x_s_high) / log S(t | x_s_low)`` at two well-separated
    time points; under proportional hazards this ratio is constant in ``t``.
    """
    a, b = coxph_scaling_ref["support"]
    # Two well-separated interior grid points; replicate covariates per row.
    t_grid = np.array([a + 0.2 * (b - a), a + 0.8 * (b - a)])
    x_d_zero = np.zeros((t_grid.size, coxph_scaling_ref["q_d"]))
    x_s_low = np.full((t_grid.size, coxph_scaling_ref["q_s"]), -1.5)
    x_s_high = np.full((t_grid.size, coxph_scaling_ref["q_s"]), 1.5)

    s_low = fitted_coxph.survival(t_grid, X=x_d_zero, X_scale=x_s_low).ravel()
    s_high = fitted_coxph.survival(t_grid, X=x_d_zero, X_scale=x_s_high).ravel()

    # Both finite and in (0, 1) — otherwise the ratio test is uninformative.
    assert np.all((s_low > 0.0) & (s_low < 1.0))
    assert np.all((s_high > 0.0) & (s_high < 1.0))
    # log-survival ratios at the two time points should differ — non-PH.
    ratio = np.log(s_high) / np.log(s_low)
    assert abs(ratio[0] - ratio[1]) > 0.01, (
        "log-survival ratio constant across t — PH not violated by scaling"
    )


def test_coxph_survival_matches_R(fitted_coxph: Coxph, coxph_scaling_ref: dict) -> None:
    """``survival()`` matches ``1 - predict(..., what='distribution')``."""
    # New data: two contrasting scaling-covariate rows at fixed x_d.
    x_d_new = np.zeros((2, coxph_scaling_ref["q_d"]))
    x_s_new = np.array([[-1.0], [1.0]])
    a, b = coxph_scaling_ref["support"]
    t_grid = np.linspace(a + 0.05 * (b - a), a + 0.95 * (b - a), 4)

    # Broadcast (k, m) -> (k*m,) per existing predict convention.
    m = x_d_new.shape[0]
    k = t_grid.shape[0]
    y_rep = np.repeat(t_grid[:, None], m, axis=1).ravel()
    X_d_rep = np.tile(x_d_new, (k, 1))
    X_s_rep = np.tile(x_s_new, (k, 1))

    surv = fitted_coxph.survival(y_rep, X=X_d_rep, X_scale=X_s_rep)
    cdf = fitted_coxph.predict(
        y_rep, X_new=X_d_rep, X_scale_new=X_s_rep, what="distribution"
    )
    np.testing.assert_allclose(surv, 1.0 - cdf, rtol=1e-10, atol=1e-12)


def test_coxph_survival_requires_X_scale(
    fitted_coxph: Coxph, coxph_scaling_ref: dict
) -> None:
    """``survival()`` errors when X_scale is omitted on a scaling fit."""
    a, b = coxph_scaling_ref["support"]
    t_grid = np.linspace(a + 0.1 * (b - a), a + 0.9 * (b - a), 3)
    x_d_new = np.zeros((3, coxph_scaling_ref["q_d"]))
    with pytest.raises(ValueError, match="X_scale_new must be"):
        fitted_coxph.survival(t_grid, X=x_d_new)


# ``Coxph(scaling=..., interacting=...)`` was rejected here until issue #106
# lifted the guard; the combined path is covered by
# tests/test_tram_coxph_interacting_scaling.py.
