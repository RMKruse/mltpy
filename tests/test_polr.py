"""Tests for Polr — proportional-odds ordinal regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import mltpy
from mltpy import OrderedVariable, OrdinalBasis, Polr
from mltpy.variables import CensoredData

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"


# ---------------------------------------------------------------------------
# OrderedVariable
# ---------------------------------------------------------------------------


class TestOrderedVariable:
    def test_K_property(self):
        v = OrderedVariable(("a", "b", "c"))
        assert v.K == 3

    def test_requires_two_levels(self):
        with pytest.raises(ValueError, match="at least 2 levels"):
            OrderedVariable(("only-one",))

    def test_unique_levels_required(self):
        with pytest.raises(ValueError, match="unique"):
            OrderedVariable(("a", "b", "a"))

    def test_encode_decode_round_trip(self):
        v = OrderedVariable(("low", "mid", "high"))
        labels = ["high", "low", "mid", "high", "low"]
        codes = v.encode(labels)
        np.testing.assert_array_equal(codes, [3, 1, 2, 3, 1])
        np.testing.assert_array_equal(v.decode(codes), labels)

    def test_unknown_label_raises(self):
        v = OrderedVariable(("low", "high"))
        with pytest.raises(ValueError, match="not in the OrderedVariable levels"):
            v.encode(["low", "middle", "high"])

    def test_decode_out_of_range_raises(self):
        v = OrderedVariable(("a", "b"))
        with pytest.raises(ValueError, match=r"Codes must be in"):
            v.decode(np.array([0, 1], dtype=np.intp))
        with pytest.raises(ValueError, match=r"Codes must be in"):
            v.decode(np.array([1, 3], dtype=np.intp))

    def test_decode_fractional_float_raises(self):
        v = OrderedVariable(("a", "b", "c"))
        with pytest.raises(ValueError, match="non-integer float"):
            v.decode(np.array([1.7, 2.0]))

    def test_decode_integer_valued_float_accepted(self):
        v = OrderedVariable(("a", "b", "c"))
        result = v.decode(np.array([1.0, 3.0, 2.0]))
        np.testing.assert_array_equal(result, ["a", "c", "b"])

    def test_decode_non_numeric_dtype_raises(self):
        v = OrderedVariable(("a", "b"))
        with pytest.raises(TypeError, match="integer or floating dtype"):
            v.decode(np.array(["1", "2"]))

    def test_from_labels_inferred_levels(self):
        labels = ["b", "a", "c", "b", "a"]
        var, cd = OrderedVariable.from_labels(labels)
        # Inferred levels are sorted unique values.
        assert var.levels == ("a", "b", "c")
        assert isinstance(cd, CensoredData)
        # Bounds for level 'a' (code 1) → (-inf, 1]; 'c' (code 3) → (2, +inf]
        assert cd.lower[0] == 1.0  # 'b' → (1, 2]
        assert cd.upper[0] == 2.0
        assert cd.lower[1] == -np.inf  # 'a' → (-inf, 1]
        assert cd.upper[1] == 1.0
        assert cd.lower[2] == 2.0  # 'c' → (2, +inf)
        assert cd.upper[2] == np.inf

    def test_from_labels_explicit_levels(self):
        labels = ["mid", "low", "high"]
        var, cd = OrderedVariable.from_labels(labels, levels=("low", "mid", "high"))
        assert var.levels == ("low", "mid", "high")
        # mid → code 2 → (1, 2]
        assert cd.lower[0] == 1.0
        assert cd.upper[0] == 2.0

    def test_encode_preserves_integer_labels(self):
        # np.asarray([1, 2, 3]) returns an int array — fine — but the dict
        # lookup must still match int keys, not numpy scalars or strings.
        v = OrderedVariable((1, 2, 3))
        codes = v.encode([3, 1, 2])
        np.testing.assert_array_equal(codes, [3, 1, 2])

    def test_encode_preserves_mixed_type_labels(self):
        # Regression: previously np.asarray([1, "a"]) coerced to ['1', 'a']
        # so the lookup against int(1) failed.
        v = OrderedVariable((1, "a"))
        codes = v.encode([1, "a", 1])
        np.testing.assert_array_equal(codes, [1, 2, 1])

    def test_from_labels_mixed_types_requires_explicit_levels(self):
        # Sorted-unique inference cannot order int + str together; surface a
        # clear error rather than silently coercing to strings.
        with pytest.raises(ValueError, match="mixed types"):
            OrderedVariable.from_labels([1, "a", 1])

    def test_from_labels_mixed_types_with_explicit_levels(self):
        var, cd = OrderedVariable.from_labels([1, "a", 1], levels=(1, "a"))
        assert var.levels == (1, "a")
        # 1 → code 1 → (-inf, 1]; "a" → code 2 → (1, +inf)
        assert cd.lower[0] == -np.inf
        assert cd.upper[0] == 1.0
        assert cd.lower[1] == 1.0
        assert cd.upper[1] == np.inf

    def test_from_labels_object_ndarray_preserves_types(self):
        # An object-dtype ndarray round-trips through .tolist() with original
        # Python scalar identities preserved.
        labels = np.array([1, "a", 1], dtype=object)
        var, cd = OrderedVariable.from_labels(labels, levels=(1, "a"))
        assert var.levels == (1, "a")
        np.testing.assert_array_equal(cd.upper, [1.0, np.inf, 1.0])


# ---------------------------------------------------------------------------
# OrdinalBasis
# ---------------------------------------------------------------------------


class TestOrdinalBasis:
    def test_K_must_be_at_least_two(self):
        with pytest.raises(ValueError, match="K must be >= 2"):
            OrdinalBasis(K=1)

    def test_order_and_support(self):
        b = OrdinalBasis(K=4)
        assert b.order == 2  # K - 2; n_params = order + 1 = K - 1 = 3
        assert b.support == (0.0, 4.0)

    def test_evaluate_one_hot(self):
        b = OrdinalBasis(K=4)
        # Cut positions 1..3 → one-hot rows of length 3
        m = b.evaluate(np.array([1, 2, 3, 1]))
        expected = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_array_equal(m, expected)

    def test_evaluate_rejects_out_of_range(self):
        b = OrdinalBasis(K=3)  # cut positions in {1, 2}
        with pytest.raises(ValueError, match=r"cut positions must be in"):
            b.evaluate(np.array([0, 1]))
        with pytest.raises(ValueError, match=r"cut positions must be in"):
            b.evaluate(np.array([1, 3]))

    def test_evaluate_rejects_non_integer(self):
        b = OrdinalBasis(K=3)
        with pytest.raises(ValueError, match="integer cut positions"):
            b.evaluate(np.array([1.5]))

    def test_derivative_is_zero(self):
        b = OrdinalBasis(K=4)
        d = b.derivative(np.array([1, 2, 3]))
        np.testing.assert_array_equal(d, np.zeros((3, 3)))

    def test_integrate_not_implemented(self):
        b = OrdinalBasis(K=3)
        with pytest.raises(NotImplementedError):
            b.integrate(np.array([1.0]))


# ---------------------------------------------------------------------------
# Polr — basic fitting
# ---------------------------------------------------------------------------


def _make_synthetic_polr(
    n: int = 200, K: int = 3, q: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    levels = tuple(f"L{k + 1}" for k in range(K))
    probs = np.full(K, 1.0 / K)
    y = rng.choice(np.array(levels), size=n, p=probs)
    X = rng.standard_normal((n, q))
    return y, X, levels


class TestPolrSmoke:
    @pytest.mark.parametrize("with_x", [False, True])
    def test_empty_y_with_explicit_levels_raises_value_error(self, with_x):
        """Polr fits CensoredData; empty y was a ZeroDivisionError (#250)."""
        with pytest.raises(ValueError, match="at least one observation"):
            Polr(levels=["a", "b", "c"]).fit([], X=np.zeros((0, 1)) if with_x else None)

    def test_fit_and_basic_attributes(self):
        y, X, levels = _make_synthetic_polr(seed=1)
        m = Polr(levels=levels).fit(y, X)
        assert m.is_fitted_
        assert m.cutpoints_.shape == (len(levels) - 1,)
        assert m.coef_.shape == (X.shape[1],)
        assert np.all(np.diff(m.cutpoints_) >= -1e-9)  # non-decreasing

    def test_predict_proba_shape_and_simplex(self):
        y, X, levels = _make_synthetic_polr(seed=2)
        m = Polr(levels=levels).fit(y, X)
        probs = m.predict_proba(X[:10])
        assert probs.shape == (10, len(levels))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()

    def test_predict_class_returns_known_labels(self):
        y, X, levels = _make_synthetic_polr(seed=3)
        m = Polr(levels=levels).fit(y, X)
        cls = m.predict_class(X[:5])
        assert all(c in levels for c in cls)

    def test_K2_binary_case(self):
        rng = np.random.default_rng(11)
        y = rng.choice(("no", "yes"), size=150, p=[0.4, 0.6])
        X = rng.standard_normal((150, 2))
        m = Polr(levels=("no", "yes")).fit(y, X)
        # K=2 ⇒ exactly 1 cutpoint, q=2 ⇒ 2 coefficients
        assert m.cutpoints_.shape == (1,)
        assert m.coef_.shape == (2,)
        probs = m.predict_proba(X[:5])
        assert probs.shape == (5, 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    def test_no_covariates_fit(self):
        y, _, levels = _make_synthetic_polr(q=0, seed=4)
        m = Polr(levels=levels).fit(y)
        assert m.coef_.shape == (0,)
        # predict_proba with no X → single row of marginal class probabilities.
        probs = m.predict_proba()
        assert probs.shape == (1, len(levels))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    def test_predict_disabled(self):
        y, X, levels = _make_synthetic_polr(seed=5)
        m = Polr(levels=levels).fit(y, X)
        with pytest.raises(NotImplementedError, match="predict_proba"):
            m.predict()

    def test_unfitted_levels_raises(self):
        m = Polr()
        with pytest.raises(mltpy.NotFittedError):
            _ = m.levels_

    def test_inferred_levels_from_pandas_categorical(self):
        pd = pytest.importorskip("pandas")
        y = pd.Categorical(
            ["high", "low", "mid", "high"],
            categories=["low", "mid", "high"],
            ordered=True,
        )
        m = Polr().fit(y)
        assert m.levels_ == ("low", "mid", "high")

    def test_predict_proba_requires_X_when_fitted_with_X(self):
        y, X, levels = _make_synthetic_polr(seed=6)
        m = Polr(levels=levels).fit(y, X)
        with pytest.raises(ValueError, match="X must be provided"):
            m.predict_proba()

    def test_predict_proba_X_shape_mismatch(self):
        y, X, levels = _make_synthetic_polr(seed=7)
        m = Polr(levels=levels).fit(y, X)
        with pytest.raises(ValueError, match=r"^X must have shape \(m, 2\)"):
            m.predict_proba(np.zeros((4, X.shape[1] + 1)))

    def test_predict_proba_refuses_X_without_covariates(self):
        """Validated by the fitted-transformation module (#321)."""
        y, _, levels = _make_synthetic_polr(q=0, seed=4)
        m = Polr(levels=levels).fit(y)
        with pytest.raises(ValueError, match=r"^X must be None"):
            m.predict_proba(np.zeros((3, 0)))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_predict_proba_refuses_non_finite_offset(self, bad):
        y, X, levels = _make_synthetic_polr(seed=6)
        m = Polr(levels=levels).fit(y, X)
        with pytest.raises(ValueError, match=r"^offset must be finite"):
            m.predict_proba(X[:2], offset=np.array([0.0, bad]))

    def test_predict_proba_refuses_row_mismatch(self):
        y, X, levels = _make_synthetic_polr(seed=6)
        m = Polr(levels=levels).fit(y, X)
        with pytest.raises(ValueError, match=r"^offset has 2 rows, expected 1 or 3"):
            m.predict_proba(X[:3], offset=np.zeros(2))

    @pytest.mark.parametrize("single", ["X", "offset"])
    def test_predict_proba_broadcasts_a_single_row(self, single):
        """One row of ``X`` or ``offset`` broadcasts against the other."""
        y, X, levels = _make_synthetic_polr(seed=6)
        m = Polr(levels=levels).fit(y, X)
        X3 = X[:3] if single == "offset" else np.repeat(X[:1], 3, axis=0)
        off3 = np.array([0.1, -0.2, 0.3]) if single == "X" else np.full(3, 0.1)
        want = m.predict_proba(X3, offset=off3)
        if single == "X":
            got = m.predict_proba(X[:1], offset=off3)
        else:
            got = m.predict_proba(X3, offset=np.array([0.1]))
        np.testing.assert_array_equal(got, want)

    def test_invalid_distribution_raises(self):
        with pytest.raises(ValueError):
            Polr(distribution="invalid")  # type: ignore[arg-type]


class TestPolrSummary:
    def test_unfitted_summary(self):
        s = Polr().summary()
        assert "fitted=False" in s

    def test_fitted_summary_contains_cutpoints_and_coefs(self):
        y, X, levels = _make_synthetic_polr(seed=8)
        m = Polr(levels=levels).fit(y, X)
        s = m.summary()
        assert "Cutpoints" in s
        assert "Coefficients" in s
        # Cut name format: "L1|L2"
        assert "|" in s


# ---------------------------------------------------------------------------
# R reference comparison
# ---------------------------------------------------------------------------


_POLR_REFS_AVAILABLE = (REFERENCE_DIR / "polr_logistic_theta.txt").exists()
_POLR_DISTRIBUTIONS = [
    ("logistic", "logistic"),
    ("probit", "normal"),
    ("cloglog", "min_extreme_value"),
]


@pytest.mark.skipif(
    not _POLR_REFS_AVAILABLE,
    reason="Polr R reference data not generated; run Rscript reference/generate_reference.R",
)
class TestPolrReference:
    """Validate Polr against R tram::Polr output for three link functions."""

    @pytest.fixture
    def fixture_data(self) -> dict:
        y_labels = (REFERENCE_DIR / "polr_y.txt").read_text().strip().splitlines()
        X_flat = np.loadtxt(REFERENCE_DIR / "polr_X.txt")
        n = len(y_labels)
        q = X_flat.size // n
        X = X_flat.reshape(n, q)
        levels = ("low", "mid", "high")
        return {"y": y_labels, "X": X, "n": n, "K": len(levels), "levels": levels}

    @pytest.mark.parametrize(("r_label", "py_dist"), _POLR_DISTRIBUTIONS)
    def test_cutpoints_match_r(self, fixture_data, r_label, py_dist):
        theta_r = np.loadtxt(REFERENCE_DIR / f"polr_{r_label}_theta.txt")
        K = fixture_data["K"]
        # In R coef(.., with_baseline=TRUE) the first K-1 entries are the
        # cutpoints (raw, no sign flip).
        cutpoints_r = theta_r[: K - 1]
        m = Polr(levels=fixture_data["levels"], distribution=py_dist).fit(
            fixture_data["y"], fixture_data["X"]
        )
        np.testing.assert_allclose(m.cutpoints_, cutpoints_r, atol=1e-3)

    @pytest.mark.parametrize(("r_label", "py_dist"), _POLR_DISTRIBUTIONS)
    def test_beta_matches_r(self, fixture_data, r_label, py_dist):
        theta_r = np.loadtxt(REFERENCE_DIR / f"polr_{r_label}_theta.txt")
        K = fixture_data["K"]
        # R parameterises h - X·β; beta_ has R's sign (coef_ is its negative,
        # tests/test_tram_shared_surface.py).
        beta_r = theta_r[K - 1 :]
        m = Polr(levels=fixture_data["levels"], distribution=py_dist).fit(
            fixture_data["y"], fixture_data["X"]
        )
        np.testing.assert_allclose(m.beta_, beta_r, atol=1e-3)

    @pytest.mark.parametrize(("r_label", "py_dist"), _POLR_DISTRIBUTIONS)
    def test_loglik_matches_r(self, fixture_data, r_label, py_dist):
        ll_r = float(np.loadtxt(REFERENCE_DIR / f"polr_{r_label}_loglik.txt"))
        m = Polr(levels=fixture_data["levels"], distribution=py_dist).fit(
            fixture_data["y"], fixture_data["X"]
        )
        assert m.result_ is not None
        np.testing.assert_allclose(m.result_.log_likelihood, ll_r, atol=1e-4)

    @pytest.mark.parametrize(("r_label", "py_dist"), _POLR_DISTRIBUTIONS)
    def test_predict_proba_matches_r(self, fixture_data, r_label, py_dist):
        proba_r_flat = np.loadtxt(REFERENCE_DIR / f"polr_{r_label}_proba.txt")
        n, K = fixture_data["n"], fixture_data["K"]
        proba_r = proba_r_flat.reshape(n, K)
        m = Polr(levels=fixture_data["levels"], distribution=py_dist).fit(
            fixture_data["y"], fixture_data["X"]
        )
        proba_py = m.predict_proba(fixture_data["X"])
        np.testing.assert_allclose(proba_py, proba_r, atol=1e-4)


# ---------------------------------------------------------------------------
# Polr.score — labels encoded with the fitted levels (#292)
# ---------------------------------------------------------------------------


def _int_labels(base: int, n: int = 120, seed: int = 21) -> tuple:
    rng = np.random.default_rng(seed)
    y = rng.integers(base, base + 4, size=n)
    X = rng.standard_normal((n, 2))
    return y, X


class TestPolrScore:
    @pytest.mark.parametrize("base", [0, 1])
    def test_integer_labels_training_score_equals_fitted_loglik(self, base):
        y, X = _int_labels(base)
        m = Polr().fit(y, X)
        np.testing.assert_allclose(m.score(y, X), m.result_.log_likelihood, rtol=1e-10)

    def test_string_labels_training_score_equals_fitted_loglik(self):
        y, X, levels = _make_synthetic_polr(seed=22)
        m = Polr().fit(y, X)
        np.testing.assert_allclose(m.score(y, X), m.result_.log_likelihood, rtol=1e-10)

    def test_pandas_categorical_training_score_equals_fitted_loglik(self):
        pd = pytest.importorskip("pandas")
        y_raw, X, _ = _make_synthetic_polr(seed=23)
        y = pd.Categorical(y_raw, categories=["L3", "L1", "L2"], ordered=True)
        m = Polr().fit(y, X)
        assert m.levels_ == ("L3", "L1", "L2")
        ll = m.result_.log_likelihood
        np.testing.assert_allclose(m.score(y, X), ll, rtol=1e-10)
        np.testing.assert_allclose(m.score(pd.Series(y), X), ll, rtol=1e-10)
        # A Categorical with other categories is matched by label value.
        y_other = pd.Categorical(y_raw, categories=["L1", "L2", "L3", "L9"])
        np.testing.assert_allclose(m.score(y_other, X), ll, rtol=1e-10)
        np.testing.assert_allclose(m.score(list(y_raw), X), ll, rtol=1e-10)

    def test_weights_and_offset_training_score_equals_fitted_loglik(self):
        y, X, levels = _make_synthetic_polr(seed=24)
        rng = np.random.default_rng(24)
        w = rng.uniform(0.2, 3.0, size=len(y))
        w[:5] = 0.0
        o = rng.normal(scale=0.5, size=len(y))
        m = Polr(levels=levels).fit(y, X, weights=w, offset=o)
        ll = m.result_.log_likelihood
        np.testing.assert_allclose(m.score(y, X, weights=w, offset=o), ll, rtol=1e-10)
        assert abs(m.score(y, X) - ll) > 1e-3

    def test_no_covariates_score(self):
        y, _, levels = _make_synthetic_polr(q=0, seed=25)
        m = Polr(levels=levels).fit(y)
        np.testing.assert_allclose(m.score(y), m.result_.log_likelihood, rtol=1e-10)

    def test_single_observation_matches_predict_proba(self):
        y, X, levels = _make_synthetic_polr(seed=26)
        m = Polr(levels=levels).fit(y, X)
        k = levels.index(y[0])
        expected = np.log(m.predict_proba(X[:1])[0, k])
        np.testing.assert_allclose(m.score(y[:1], X[:1]), expected, rtol=1e-10)

    def test_far_tail_row_is_finite_in_log_space(self):
        """A lowest-level row with x'β = -800: log F, not log(0) (logistic)."""
        y, X, levels = _make_synthetic_polr(seed=27)
        m = Polr(levels=levels).fit(y, X)
        target = -800.0
        X_far = (target * m.coef_ / (m.coef_ @ m.coef_))[None, :]
        eta = m.cutpoints_[0] + target
        expected = eta - np.log1p(np.exp(eta))  # log of the logistic CDF
        np.testing.assert_allclose(m.score([levels[0]], X_far), expected, rtol=1e-10)

    def test_unknown_label_raises_naming_y_and_levels(self):
        y, X, levels = _make_synthetic_polr(seed=28)
        m = Polr(levels=levels).fit(y, X)
        y_bad = y.copy().astype(object)
        y_bad[3] = "L9"
        with pytest.raises(ValueError, match=r"^y .*\('L1', 'L2', 'L3'\)"):
            m.score(y_bad, X)

    def test_integer_labels_not_shifted(self):
        """1-based codes are labels, not positions: 0 is unknown after a fit on 1..4."""
        y, X = _int_labels(1)
        m = Polr().fit(y, X)
        with pytest.raises(ValueError, match=r"^y .*\(1, 2, 3, 4\)"):
            m.score(np.array([0, 1]), X[:2])

    def test_before_fit_raises(self):
        with pytest.raises(mltpy.NotFittedError):
            Polr(levels=["a", "b"]).score(["a", "b"])

    @pytest.mark.parametrize("with_x", [False, True])
    def test_empty_y_raises(self, with_x):
        y, X, levels = _make_synthetic_polr(seed=29)
        m = Polr(levels=levels).fit(y, X if with_x else None)
        X_empty = np.zeros((0, X.shape[1])) if with_x else None
        with pytest.raises(ValueError, match="at least one observation"):
            m.score([], X_empty)

    @pytest.mark.parametrize(
        ("kwarg", "match"),
        [("X", "X"), ("weights", "weights"), ("offset", "offset")],
    )
    def test_shape_mismatch_raises(self, kwarg, match):
        y, X, levels = _make_synthetic_polr(seed=30)
        m = Polr(levels=levels).fit(y, X)
        bad = {"X": X[:-1], "weights": np.ones(len(y) - 1), "offset": np.zeros(3)}
        kwargs = {"X": X, kwarg: bad[kwarg]}
        with pytest.raises(ValueError, match=match):
            m.score(y, **kwargs)


_POLR_NEWDATA_REFS_AVAILABLE = (
    REFERENCE_DIR / "polr_logistic_newdata_loglik.txt"
).exists()


@pytest.mark.skipif(
    not _POLR_NEWDATA_REFS_AVAILABLE,
    reason="Polr newdata references missing; run Rscript reference/generate_reference.R",
)
class TestPolrScoreReference:
    """Polr.score on new data vs R ``logLik(<Polr>, newdata = nd, w = w)``."""

    @pytest.mark.parametrize(("r_label", "py_dist"), _POLR_DISTRIBUTIONS)
    @pytest.mark.parametrize("weighted", [False, True])
    def test_newdata_loglik_matches_r(self, r_label, py_dist, weighted):
        levels = ("low", "mid", "high")
        y_train = (REFERENCE_DIR / "polr_y.txt").read_text().split()
        X_train = np.loadtxt(REFERENCE_DIR / "polr_X.txt").reshape(len(y_train), -1)
        y_new = (REFERENCE_DIR / "polr_newdata_y.txt").read_text().split()
        X_new = np.loadtxt(REFERENCE_DIR / "polr_newdata_X.txt").reshape(len(y_new), -1)
        w_new = np.loadtxt(REFERENCE_DIR / "polr_newdata_w.txt")
        ll_r = np.loadtxt(REFERENCE_DIR / f"polr_{r_label}_newdata_loglik.txt")
        theta_r = np.loadtxt(REFERENCE_DIR / f"polr_{r_label}_theta.txt")

        m = Polr(levels=levels, distribution=py_dist).fit(y_train, X_train)
        # Evaluate at R's coefficients; mltpy's β is negated (h + xβ).
        K = len(levels)
        m.theta_ = np.concatenate([theta_r[: K - 1], -theta_r[K - 1 :]])
        result = m.score(y_new, X_new, weights=w_new if weighted else None)
        np.testing.assert_allclose(result, ll_r[int(weighted)], rtol=1e-6, atol=1e-10)
