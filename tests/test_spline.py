"""R's monotone Hyman spline and ``approx`` ported in ``mltpy._spline`` (#303).

R's ``qmlt`` inverts the CDF grid through ``mlt:::.invf``:
``spline(x, y, method = "hyman")`` (FMM cubic, slopes clamped by
``hyman_filter``, coefficients rebuilt by ``spl_coef_conv``, evaluated at
``seq.int(min x, max x, length.out = 3n)``) and then ``approx`` of the
swapped pairs.  The references come from
``reference/generate_hyman_reference.R``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from numpy.typing import NDArray

from mltpy._spline import (
    approx,
    approx_sorted,
    hyman_coefficients,
    hyman_spline,
    r_seq,
    regularize_values,
    spline_eval,
)

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"

_SPLINE_CASES = ("inc2", "inc3", "inc4", "inc50", "flat", "ties", "decreasing")


def _load(prefix: str) -> dict[str, NDArray[np.float64]]:
    return {
        k: np.atleast_1d(np.loadtxt(REF_DIR / f"{prefix}_{k}.txt"))
        for k in ("x", "y", "xout", "yout")
    }


class TestHymanSplineMatchesR:
    @pytest.mark.parametrize("case", _SPLINE_CASES)
    def test_spline_matches_r(self, case: str) -> None:
        ref = _load(f"hyman_{case}")
        xout, yout = hyman_spline(ref["x"], ref["y"])
        np.testing.assert_allclose(xout, ref["xout"], rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(yout, ref["yout"], rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("case", _SPLINE_CASES)
    def test_output_count_is_three_per_regularised_point(self, case: str) -> None:
        ref = _load(f"hyman_{case}")
        ux, _ = regularize_values(ref["x"], ref["y"])
        xout, _ = hyman_spline(ref["x"], ref["y"])
        assert xout.size == 3 * ux.size == ref["xout"].size

    @pytest.mark.parametrize("case", _SPLINE_CASES)
    def test_r_seq_matches_r_seq_int_to_an_ulp(self, case: str) -> None:
        """R's arm64 build fuses ``from + i·by``: equal to the last bit only."""
        ref = _load(f"hyman_{case}")
        got = r_seq(float(ref["xout"][0]), float(ref["xout"][-1]), ref["xout"].size)
        np.testing.assert_allclose(got, ref["xout"], rtol=4.5e-16, atol=0.0)
        assert got[0] == ref["xout"][0]
        assert got[-1] == ref["xout"][-1]

    def test_inc50_reference_has_a_clamped_slope(self) -> None:
        """The R script asserts a clamp; the port's FMM slopes show it too."""
        ref = _load("hyman_inc50")
        hym = hyman_coefficients(ref["x"], ref["y"])
        fmm = hyman_coefficients(ref["x"], ref["y"], filter_slopes=False)
        assert np.max(np.abs(hym.b - fmm.b)) > 1e-6


class TestHymanAnalytical:
    @staticmethod
    def _cubic(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return 0.5 * x**3 - 0.4 * x**2 + 0.3 * x + 1.0

    def test_reproduces_monotone_cubic_where_no_slope_is_clamped(self) -> None:
        """FMM ends are exact for a cubic; unclamped Hyman slopes keep it."""
        x = np.array([0.0, 0.3, 0.7, 1.0, 1.6, 2.0, 2.9, 3.0])
        y = self._cubic(x)
        coef = hyman_coefficients(x, y)
        fmm = hyman_coefficients(x, y, filter_slopes=False)
        np.testing.assert_array_equal(coef.b, fmm.b)  # nothing clamped
        u = np.linspace(0.0, 3.0, 301)
        np.testing.assert_allclose(spline_eval(coef, u), self._cubic(u), rtol=1e-12)

    def test_unclamped_segments_keep_the_cubic(self) -> None:
        """A kink forces clamps; segments whose end slopes are unclamped
        still reproduce the FMM interpolant."""
        x = np.linspace(0.0, 3.0, 13)
        y = np.where(x < 1.5, 0.1 * x, 0.15 + 5.0 * (x - 1.5))
        coef = hyman_coefficients(x, y)
        fmm = hyman_coefficients(x, y, filter_slopes=False)
        clamped = coef.b != fmm.b
        assert np.any(clamped)
        for i in range(x.size - 1):
            if clamped[i] or clamped[i + 1]:
                continue
            u = np.linspace(x[i], x[i + 1], 7)
            np.testing.assert_allclose(
                spline_eval(coef, u), spline_eval(fmm, u), rtol=1e-12, atol=1e-14
            )

    def test_two_points_are_linear(self) -> None:
        xout, yout = hyman_spline(np.array([1.0, 3.0]), np.array([2.0, 6.0]))
        np.testing.assert_allclose(yout, 2.0 * xout, rtol=1e-15)

    def test_flat_data_is_flat(self) -> None:
        _, yout = hyman_spline(np.arange(5.0), np.full(5, 0.25))
        np.testing.assert_array_equal(yout, 0.25)

    def test_unsorted_points_take_their_own_segments(self) -> None:
        """R's point-by-point walk: order of ``u`` does not change values."""
        ref = _load("hyman_inc50")
        coef = hyman_coefficients(ref["x"], ref["y"])
        u = np.random.default_rng(303).permutation(ref["xout"])
        want = spline_eval(coef, np.sort(u))
        got = spline_eval(coef, u)
        np.testing.assert_allclose(np.sort(got), want, rtol=1e-14, atol=1e-16)
        np.testing.assert_allclose(
            got, np.interp(u, ref["xout"], ref["yout"]), rtol=1e-6, atol=1e-10
        )

    def test_interpolates_the_nodes(self) -> None:
        ref = _load("hyman_inc50")
        coef = hyman_coefficients(ref["x"], ref["y"])
        np.testing.assert_allclose(
            spline_eval(coef, ref["x"]), ref["y"], rtol=1e-13, atol=1e-15
        )


class TestHymanStability:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_output_is_monotone_on_steep_cdf_data(self, seed: int) -> None:
        """Hyman's clamp keeps an increasing spline on near-step CDF data."""
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(0.0, 10.0, 40))
        x = np.unique(x)
        y = 1.0 / (1.0 + np.exp(-25.0 * (x - 5.0)))
        _, yout = hyman_spline(x, y)
        assert np.all(np.diff(yout) >= -1e-15)

    def test_decreasing_output_is_monotone(self) -> None:
        x = np.linspace(0.0, 4.0, 20)
        y = np.where(x < 2.0, 1.0, 1e-12)
        _, yout = hyman_spline(x, y)
        assert np.all(np.diff(yout) <= 1e-15)

    def test_inputs_are_not_modified(self) -> None:
        x = np.array([2.0, 0.0, 1.0])
        y = np.array([0.9, 0.1, 0.5])
        x0, y0 = x.copy(), y.copy()
        hyman_spline(x, y)
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(y, y0)

    def test_float64_output(self) -> None:
        xout, yout = hyman_spline(np.array([0, 1, 2]), np.array([0, 1, 3]))
        assert xout.dtype == np.float64
        assert yout.dtype == np.float64


class TestHymanErrors:
    def test_non_monotone_y_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'y'.*increasing or decreasing"):
            hyman_spline(np.arange(4.0), np.array([0.0, 0.5, 0.4, 1.0]))

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x'.*at least 2.*got 0"):
            hyman_spline(np.array([]), np.array([]))

    def test_one_point_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x'.*at least 2.*got 1"):
            hyman_spline(np.array([1.0]), np.array([2.0]))

    def test_ties_collapsing_to_one_point_raise(self) -> None:
        with pytest.raises(ValueError, match=r"'x'.*at least 2.*got 1"):
            hyman_spline(np.array([1.0, 1.0]), np.array([0.0, 1.0]))

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x' and 'y'.*same length"):
            hyman_spline(np.arange(3.0), np.arange(4.0))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_raises(self, bad: float) -> None:
        with pytest.raises(ValueError, match=r"'y'.*finite"):
            hyman_spline(np.arange(3.0), np.array([0.0, bad, 1.0]))

    def test_two_dimensional_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x'.*one-dimensional"):
            hyman_spline(np.zeros((2, 2)), np.zeros((2, 2)))


class TestApprox:
    def test_matches_r_with_ties(self) -> None:
        ref = _load("approx_ties")
        got = approx(ref["x"], ref["y"], ref["xout"])
        np.testing.assert_allclose(got, ref["yout"], rtol=1e-6, atol=1e-10)

    def test_ties_merge_by_mean(self) -> None:
        """A tied curve: ``x = 1`` carries ``y = 1`` and ``3``, merged to 2."""
        x = np.array([0.0, 1.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 3.0, 4.0])
        got = approx(x, y, np.array([0.5, 1.0, 1.5]))
        np.testing.assert_allclose(got, [1.0, 2.0, 3.0], rtol=1e-15)

    def test_unsorted_input(self) -> None:
        got = approx(np.array([2.0, 0.0, 1.0]), np.array([4.0, 0.0, 1.0]), [1.5])
        np.testing.assert_allclose(got, [2.5], rtol=1e-15)

    def test_outside_range_is_infinite(self) -> None:
        got = approx(np.array([0.0, 1.0]), np.array([0.0, 1.0]), [-0.5, 1.5])
        np.testing.assert_array_equal(got, [-np.inf, np.inf])

    def test_nan_xout_propagates(self) -> None:
        got = approx(np.array([0.0, 1.0]), np.array([0.0, 1.0]), [np.nan, 0.5])
        assert np.isnan(got[0])
        assert got[1] == 0.5

    def test_nodes_return_node_values(self) -> None:
        x = np.array([0.0, 0.3, 0.7, 1.0])
        y = np.array([5.0, 6.0, 7.0, 9.0])
        np.testing.assert_array_equal(approx(x, y, x), y)

    def test_empty_xout(self) -> None:
        got = approx(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([]))
        assert got.shape == (0,)

    def test_sorted_empty_table_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x'.*at least 1.*got 0"):
            approx_sorted(np.array([]), np.array([]), [0.0])

    def test_one_point_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x'.*at least 2.*got 1"):
            approx(np.array([0.0, 0.0]), np.array([1.0, 2.0]), [0.0])

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'x' and 'y'.*same length"):
            approx(np.arange(3.0), np.arange(2.0), [0.0])


class TestRegularizeValues:
    def test_sorts_and_merges_ties_by_mean(self) -> None:
        ux, uy = regularize_values(
            np.array([2.0, 1.0, 0.0, 1.0]), np.array([5.0, 2.0, 0.0, 4.0])
        )
        np.testing.assert_array_equal(ux, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(uy, [0.0, 3.0, 5.0])

    def test_empty(self) -> None:
        ux, uy = regularize_values(np.array([]), np.array([]))
        assert ux.size == uy.size == 0


class TestRSeq:
    def test_ends_are_exact(self) -> None:
        s = r_seq(0.1, 0.7, 7)
        assert s[0] == 0.1
        assert s[-1] == 0.7

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_short(self, n: int) -> None:
        s = r_seq(1.0, 2.0, n)
        assert s.size == n
        assert s[0] == 1.0

    def test_zero_length_raises(self) -> None:
        with pytest.raises(ValueError, match=r"'length_out'.*>= 1.*got 0"):
            r_seq(0.0, 1.0, 0)
