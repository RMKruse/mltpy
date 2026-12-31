"""Calibrate the independent reference before using it to judge the library.

Provenance: mathematics audits 173/183. Calibration bounds below reproduce
those reports, and are at least 10x tighter than the acceptance gates:
F/row 1e-9; gradient 1e-7 + 1e-6*abs(g); Hessian 1e-6 + 1e-5*abs(H).
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, cast

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import integrate

# JSON records contain heterogeneous arrays, scalars and metadata.
type Record = dict[str, Any]
FIXTURE = Path(__file__).parent / "fixtures" / "likelihood_oracle_r.json"
R_DATA: Record = json.loads(FIXTURE.read_text())


def test_oracle_imports_without_mltpy() -> None:
    """Reject direct imports in any scope, and indirect imports on loading."""
    for node in ast.walk(ast.parse(Path(O.__file__).read_text())):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        assert all(name.split(".")[0] != "mltpy" for name in modules)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import builtins
import runpy
import sys
original = builtins.__import__
def independent(name, *args, **kwargs):
    if name.split('.')[0] == 'mltpy':
        raise AssertionError('The oracle must not import mltpy')
    return original(name, *args, **kwargs)
builtins.__import__ = independent
oracle = runpy.run_path(sys.argv[1])
assert not any(name.split('.')[0] == 'mltpy' for name in sys.modules)
""",
            str(Path(O.__file__).resolve()),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("order", range(1, 13))
def test_bernstein_against_rationals(order: int) -> None:
    support = (Fraction(1, 2), Fraction(7, 2))
    for num in (0, 1, 7, 13, 17, 30):
        y = Fraction(1, 2) + Fraction(3 * num, 30)
        vals, ders = O.bernstein_exact(y, order, support)
        B, D = O.bernstein(np.array([float(y)]), order, (0.5, 3.5))
        # Audit grid (3.9e-16), extended from five orders to every order 1..12.
        for got, exact in ((B[0], vals), (D[0], ders)):
            truth = np.array([float(v) for v in exact])
            assert_allclose(got, truth, rtol=0, atol=5e-16)


@pytest.mark.parametrize("link", O.LINKS)
def test_interval_against_quadrature(link: str) -> None:
    """Integrate a rescaled density so extreme tails never underflow."""
    for a, b in ((-10.0, -5.0), (-1.0, 1.0), (0.0, 0.1), (5.0, 10.0)):
        if link == "exponential" and b <= 0:
            assert np.isneginf(O.log_interval(np.array([a]), np.array([b]), link)[0])
            continue
        lo = max(a, 0.0) if link == "exponential" else a
        mode = np.clip(0.0, lo, b)
        peak = float(O.logpdf(np.array([mode]), link)[0])

        def density(x: float) -> float:
            return float(np.exp(O.logpdf(np.array([x]), link)[0] - peak))

        # Splitting at zero keeps Laplace's kink out of each integration region.
        points = [0.0] if lo < 0 < b else None
        integral = integrate.quad(
            density, lo, b, points=points, epsabs=0, epsrel=1e-12
        )[0]
        truth = peak + np.log(integral)
        got = O.log_interval(np.array([a]), np.array([b]), link)[0]
        assert_allclose(got, truth, rtol=0, atol=1e-10)


@pytest.mark.parametrize("link", O.LINKS)
def test_narrow_interval_reference(link: str) -> None:
    """Reproduce the corpus grid, including widths of only a few ulps."""
    hi_a = 3.5 if link == "min_extreme_value" else 12.0
    for a in np.linspace(-8.0, hi_a, 25):
        for width in (1e-14, 1e-10, 1e-6, 1e-3, 1e-2, 0.1, 0.5, 2.0):
            b = a + width
            w = b - a  # The realised width matters at machine precision.
            if link == "exponential" and b <= 0:
                assert np.isneginf(
                    O.interval_reference(np.array([a]), np.array([b]), link)[0]
                )
                continue
            if link == "laplace" and a < 0 < b:
                continue  # Smooth-branch quadrature only; kink calibration is separate.
            got = O.interval_reference(np.array([a]), np.array([b]), link)[0]
            if link == "logistic":
                truth = (
                    a + np.log(np.expm1(w)) - np.log1p(np.exp(a)) - np.log1p(np.exp(b))
                )
            elif link == "min_extreme_value":
                truth = -np.exp(a) + np.log(-np.expm1(-np.exp(a) * np.expm1(w)))
            elif link == "max_extreme_value":
                truth = -np.exp(-b) + np.log(-np.expm1(-np.exp(-b) * np.expm1(w)))
            elif link == "exponential":
                lo = max(a, 0.0)
                truth = -lo + np.log(-np.expm1(-(b - lo)))
            elif link == "laplace":
                anchor = a if a >= 0 else -b
                truth = -anchor - np.log(2) + np.log(-np.expm1(-w))
            elif link == "cauchy":
                truth = np.log(np.arctan2(w, 1 + a * b)) - np.log(np.pi)
            elif w < 1e-3:
                mid = a + w / 2
                truth = (
                    -(mid**2) / 2
                    - np.log(2 * np.pi) / 2
                    + np.log(w)
                    + np.log1p(w**2 / 24 * (mid**2 - 1))
                )
            else:
                q = integrate.quad(
                    lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi),
                    a,
                    b,
                    epsabs=0,
                    epsrel=1e-13,
                )[0]
                truth = np.log(q)
            assert_allclose(got, truth, rtol=0, atol=1e-11)


def interaction_case(
    xbasis: str, ns: int, varying_offset: bool
) -> tuple[O.InteractionDesign, O.Arr]:
    """The audit's seeded design, without any library basis objects."""
    rng = np.random.default_rng(1830)
    n = 60
    y = rng.uniform(1.0, 3.0, n)
    if xbasis == "bernstein":
        x = rng.uniform(0.0, 1.0, n)
        bx = O.bernstein(x, 2, (0.0, 1.0))[0]
    else:
        low = 0 if xbasis == "onehot" else 1
        codes = rng.integers(low, low + 3, n)
        codes[:3] = np.arange(low, low + 3)
        bx = np.eye(3)[codes - low]
    a, ad = O.bernstein(y, 3, (0.5, 3.5))
    Xs = rng.normal(size=(n, ns)) * 0.5 if ns else None
    offset = rng.normal(size=n) * 0.2 if varying_offset else None
    weights = rng.uniform(0.2, 3.0, n)
    d = O.InteractionDesign("normal", a, ad, bx, Xs, offset, weights)
    Th = np.linspace(-1.5, 1.5, 4)[:, None] + np.array([0.0, 0.3, -0.2])
    return d, np.concatenate([Th.ravel(), np.array([0.25, -0.15])[:ns]])


@pytest.mark.slow
@pytest.mark.parametrize("xbasis", ("bernstein", "onehot", "ordinal"))
@pytest.mark.parametrize("ns", (0, 1, 2))
@pytest.mark.parametrize("varying_offset", (False, True))
def test_normal_interaction_closed_form(
    xbasis: str, ns: int, varying_offset: bool
) -> None:
    d, theta = interaction_case(xbasis, ns, varying_offset)
    T = np.einsum("ij,ik->ijk", d.a, d.bx).reshape(60, -1)
    D = np.einsum("ij,ik->ijk", d.ad, d.bx).reshape(60, -1)
    assert d.weights is not None
    w = d.weights
    for point in ("start", "perturbed", "tail"):
        t = theta.copy()
        if point == "perturbed":
            t += np.random.default_rng(183).normal(scale=0.1, size=t.size)
            t[: d.pq] = np.sort(t[: d.pq].reshape(4, 3), axis=0).ravel()
        elif point == "tail":
            t[: d.pq] *= 4
        g, gp = T @ t[: d.pq], D @ t[: d.pq]
        f = np.ones(60) if d.Xs is None else np.exp(0.5 * (d.Xs @ t[d.pq :]))
        h = g * f + (0 if d.offset is None else d.offset)
        Htt = T.T @ ((w * f**2)[:, None] * T) + D.T @ ((w / gp**2)[:, None] * D)
        expected = Htt / d.W
        if d.Xs is not None:
            # NLL_i = h^2/2 - log(gp) - s.gamma/2 + constant.
            Htg = T.T @ ((w * 0.5 * f * (g * f + h))[:, None] * d.Xs)
            Hgg = d.Xs.T @ ((w * 0.25 * g * f * (g * f + h))[:, None] * d.Xs)
            expected = np.block([[Htt, Htg], [Htg.T, Hgg]]) / d.W
        got = O.hess_cs_richardson(d.F, t)
        # Historical maxima: 9.7e-14 unscaled, 6.2e-13 scaled.
        assert_allclose(got, expected, rtol=0, atol=1e-12)
        assert_allclose(
            O.grad_complex_step(d.F, t), O.grad_richardson(d.F, t), rtol=0, atol=8.2e-12
        )


@pytest.mark.parametrize("link", ("exponential", "laplace"))
def test_nonanalytic_link_closed_form(link: str) -> None:
    """Richardson^2 route, away from the exponential support/Laplace kink."""
    y = np.linspace(0.1, 0.9, 7)
    B, D = O.bernstein(y, 2, (0.0, 1.0))
    theta = np.array([1.0, 2.5, 3.0])
    d = O.Design(link, 2, (0.0, 1.0), y, y, y)

    def fun(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t)

    def gfun(t: O.Arr) -> O.Arr:
        return O.grad_richardson(fun, t)

    hp = D @ theta
    expected_g = np.mean(B - D / hp[:, None], axis=0)
    expected_H = D.T @ (D / hp[:, None] ** 2) / len(y)
    assert_allclose(gfun(theta), expected_g, rtol=0, atol=1e-10)
    got = O.hess_richardson_of_grad(gfun, theta, h=1e-2)
    assert_allclose(got, expected_H, rtol=0, atol=1e-8)


@pytest.mark.parametrize("link", ("logistic", "normal", "min_extreme_value"))
def test_ordinal_derivative_calibration(link: str) -> None:
    """The corpus's K=4, seed=0, perturbed-point calibration (max 4.1e-13)."""
    rng = np.random.default_rng(1835)
    n, K = 200, 4
    X = rng.normal(size=(n, 2)) * 0.7
    beta = np.array([0.8, -0.5])
    cut = (
        np.linspace(-1.5, 0.8, K - 1)
        if link == "min_extreme_value"
        else np.linspace(-1.0, 1.0, K - 1)
    )
    offset = rng.normal(size=n) * 0.2
    u = rng.uniform(size=n)
    if link == "normal":
        z = rng.normal(size=n)
    elif link == "logistic":
        z = np.log(u) - np.log1p(-u)
    else:
        z = np.log(-np.log1p(-u))
    eta = X @ beta + offset
    level = 1 + np.sum(cut[None, :] + eta[:, None] < z[:, None], axis=1)
    level[:K] = np.arange(1, K + 1)
    d = O.OrdinalDesign(link, K, level, X, offset, rng.uniform(0.2, 3.0, n))
    t = np.concatenate([cut, beta])
    t += np.random.default_rng(183).normal(scale=0.1, size=t.size)
    t[: K - 1] = np.sort(t[: K - 1])
    assert_allclose(
        O.grad_complex_step(d.F, t), O.grad_richardson(d.F, t), rtol=0, atol=5e-13
    )


@pytest.mark.parametrize("sign", (-1, 1))
def test_laplace_interaction_branch(sign: int) -> None:
    d, t = interaction_case("bernstein", 1, True)
    d.link = "laplace"
    t[: d.pq] += sign * 4
    expected = d.rows(t)
    d.branch = np.full(len(d.a), float(sign))
    assert_allclose(d.rows(t), expected, rtol=0, atol=1e-14)
    assert_allclose(
        O.grad_complex_step(d.F, t), O.grad_richardson(d.F, t), rtol=0, atol=8.2e-12
    )


def array(record: Record, key: str) -> O.Arr | None:
    value = record[key]
    return None if value is None else np.array(value, dtype=np.float64)


@pytest.mark.parametrize("record", R_DATA["shift"], ids=lambda r: r["id"])
def test_r_shift_map(record: Record) -> None:
    d = O.Design(
        record["link"],
        record["order"],
        tuple(record["support"]),
        np.array(record["exact"], dtype=float),
        np.array(record["lower"], dtype=float),
        np.array(record["upper"], dtype=float),
        array(record, "X"),
        array(record, "Xs"),
        array(record, "offset"),
        array(record, "weights"),
        array(record, "tl"),
    )
    t = np.array(record["theta"])
    expected = record["expected"]
    ex = np.isfinite(d.exact)
    h = O._h_at(d, d.exact, ex, t)
    if d.offset is not None:
        h -= d.offset[ex]  # R trafo excludes the offset; logLik includes it.
    assert_allclose(h, expected["trafo_exact"], rtol=0, atol=1e-14)

    def fun(s: O.CArr) -> O.Scalar:
        return O.mean_nll(d, s)

    assert_allclose(fun(t), -expected["logLik"] / d.W, rtol=1e-6, atol=1e-10)
    assert_allclose(fun(t), -expected["logLik"] / d.W, rtol=0, atol=1e-10)
    # mlt::estfun stores NLL-gradient rows (audit analyse.py), not logLik scores.
    grad = O.grad_complex_step if d.link in O.ANALYTIC else O.grad_richardson
    assert_allclose(
        grad(fun, t), np.array(expected["score_sum"]) / d.W, rtol=1e-6, atol=1e-10
    )
    if d.link in O.ANALYTIC:
        assert_allclose(grad(fun, t), O.grad_richardson(fun, t), rtol=0, atol=8.2e-12)


@pytest.mark.parametrize("record", R_DATA["interaction"], ids=lambda r: r["id"])
def test_r_interaction_map(record: Record) -> None:
    a, ad = O.bernstein(
        np.array(record["y"]), record["y_order"], tuple(record["y_support"])
    )
    x = np.array(record["x"])
    bx = (
        O.bernstein(x, record["x_order"], (0.0, 1.0))[0]
        if record["xbasis"] == "bernstein"
        else np.eye(record["q"])[x.astype(int)]
    )
    d = O.InteractionDesign(
        record["link"],
        a,
        ad,
        bx,
        array(record, "Xs"),
        array(record, "offset"),
        array(record, "weights"),
    )
    t = np.array(record["theta"])
    expected = record["expected"]
    p, q = record["p"], record["q"]
    perm = np.concatenate(
        [np.arange(p * q).reshape(p, q).ravel(order="F"), np.arange(p * q, len(t))]
    )
    np.testing.assert_array_equal(perm + 1, expected["perm"])
    # Reconstruct R's tensor model.matrix and y-fastest parameter vector.
    MM = np.einsum("ik,ij->ikj", bx, a).reshape(len(a), -1)
    h = MM @ t[perm[: p * q]]
    if d.Xs is not None:
        h *= np.exp(0.5 * (d.Xs @ t[p * q :]))
    assert_allclose(h, expected["trafo_exact"], rtol=0, atol=1e-14)
    assert_allclose(d.F(t), -expected["logLik"] / d.W, rtol=1e-6, atol=1e-10)
    assert_allclose(d.F(t), -expected["logLik"] / d.W, rtol=0, atol=1e-10)
    g_r = np.array(expected["score_sum"])[np.argsort(perm)] / d.W
    assert_allclose(O.grad_complex_step(d.F, t), g_r, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("record", R_DATA["polr"], ids=lambda r: r["id"])
def test_r_polr_map(record: Record) -> None:
    d = O.OrdinalDesign(
        record["link"],
        record["K"],
        np.array(record["level"], dtype=np.int64),
        array(record, "X"),
        array(record, "offset"),
        array(record, "weights"),
    )
    t = np.array(record["theta"])
    m = d.K - 1
    expected = record["expected"]
    t_r = np.concatenate([t[:m], -t[m:]])
    assert d.X is not None
    h = t_r[:m] - d.X[0] @ t_r[m:]
    assert_allclose(h, expected["trafo_row1"], rtol=0, atol=1e-14)
    assert_allclose(d.F(t), -expected["logLik"] / d.W, rtol=1e-6, atol=1e-10)
    assert_allclose(d.F(t), -expected["logLik"] / d.W, rtol=0, atol=1e-10)
    g_r = np.array(expected["score_sum"]) / d.W
    g_r[m:] *= -1
    assert_allclose(O.grad_complex_step(d.F, t), g_r, rtol=1e-6, atol=1e-10)


def test_zero_weight_rows_are_excluded() -> None:
    d = O.Design(
        "normal",
        1,
        (0.0, 1.0),
        np.full(2, np.nan),
        np.array([0.2, 0.4]),
        np.array([0.3, 0.4]),
        weights=np.array([1.0, 0.0]),
    )
    t = np.array([-1.0, 1.0])
    expected = -O.log_interval(np.array([-0.6]), np.array([-0.4]), "normal")[0]
    assert_allclose(O.mean_nll(d, t), expected, rtol=0, atol=1e-14)


def test_witness_reference_values() -> None:
    """The oracle's own calibrations, independent of the library.

    An interval probability against quadrature, and the exact normal NLL at a
    point with h ≈ 40 against its closed form.
    """
    interval = -O.log_interval(np.array([5.0]), np.array([10.0]), "normal")[0]
    q = integrate.quad(
        lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi), 5, 10, epsabs=0, epsrel=1e-13
    )[0]
    assert_allclose(interval, -np.log(q), rtol=0, atol=1e-12)
    y = np.array([0.5])
    d = O.Design("normal", 1, (0.0, 1.0), y, y, y)
    assert_allclose(
        O.mean_nll(d, np.array([40.0, 41.0])), 821.0439385332047, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("0x1.4abbced82af3dp+4", "0x1.4abbced82db66p+4", -948935665.637537),
        ("0x1.68521483636e7p+4", "0x1.6852148366310p+4", -6030158270.0736065),
        ("0x1.55ce2cb7f70d7p+4", "0x1.55ce2cb80893ap+4", -1895665149.4628596),
    ],
)
def test_extreme_ev_reference(a: str, b: str, expected: float) -> None:
    """Trajectory witnesses independently evaluated at 80 decimal digits.

    At these magnitudes a float64 ulp exceeds the absolute gate. The expected
    values are the nearest representable log-probabilities, not rounded
    differences of two already-rounded exponential endpoints.
    """
    from mltpy.likelihood import _get_dist, _log_diff_ndtr

    lo, hi = float.fromhex(a), float.fromhex(b)
    for link, lower, upper in (
        ("min_extreme_value", lo, hi),
        ("max_extreme_value", -hi, -lo),
    ):
        aa, bb = np.array([lower]), np.array([upper])
        assert O.decimal_ev_interval(lower, upper, link) == expected
        assert O.interval_reference(aa, bb, link)[0] == expected
        assert _log_diff_ndtr(aa, bb, _get_dist(link))[0] == expected


def test_library_normal_upper_tail_witness() -> None:
    from mltpy.basis import BernsteinBasis
    from mltpy.likelihood import negative_log_likelihood
    from mltpy.variables import CensoredData, CensoringType

    d = O.Design(
        "normal", 1, (0.0, 1.0), np.array([np.nan]), np.array([0.0]), np.array([1.0])
    )
    t = np.array([5.0, 10.0])
    cd = CensoredData.interval_censored(d.lower, d.upper)
    got = negative_log_likelihood(
        t, BernsteinBasis(1, (0.0, 1.0)), cd, censoring=CensoringType.INTERVAL
    )
    assert_allclose(cast(float, got), O.mean_nll(d, t), rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# Exponential support kink: feasible-side derivative (ADR 0011, Decision 1)
# ---------------------------------------------------------------------------

# h at the kink row's lower endpoint: just above the kink, inside the band
# -1e-8 <= h <= 0 (its closed end included), then below it from the next float
# down. True marks the smooth (feasible-side) derivative.
ABOVE_KINK = (1e-9,)
IN_BAND = (0.0, -1e-16, -1e-9, -5e-9, -1e-8)
BELOW_BAND = (float(np.nextafter(-1e-8, -1.0)), -2e-8, -1e-3)
KINK_POINTS = [(h, True) for h in ABOVE_KINK + IN_BAND] + [
    (h, False) for h in BELOW_BAND
]
KINK_X = np.array([0.7, -0.4])
KINK_S = np.array([0.5, 1.2])
type KinkKind = Literal["interval", "survival", "exact", "truncated"]
KINK_KINDS: tuple[KinkKind, ...] = ("interval", "survival", "exact", "truncated")


def kink_design(kind: KinkKind, h_kink: float) -> tuple[O.Design, O.Arr]:
    """Two rows whose row 0 has h = h_kink at the support end y = 0.

    Order 1 on (0, 1): h(y|x) = (θ0 (1 - y) + θ1 y) exp(0.5 s γ) + x β, at
    θ = (h_kink, 2, 0, 0), so h(0|x) = θ0 exactly. Row 1 stays inside the
    support.
    """
    nan, tl = np.full(2, np.nan), None
    if kind == "interval":
        exact, lower, upper = nan, np.array([0.0, 0.25]), np.array([0.5, 0.75])
    elif kind == "survival":
        exact, lower, upper = nan, np.array([0.0, 0.25]), np.full(2, np.inf)
    elif kind == "exact":
        exact = lower = upper = np.array([0.0, 0.6])
    elif kind == "truncated":
        exact = lower = upper = np.array([0.4, 0.6])
        tl = np.array([0.0, 0.1])
    else:
        raise ValueError(f"kind must be a KinkKind, received {kind!r}")
    d = O.Design(
        "exponential",
        1,
        (0.0, 1.0),
        exact,
        lower,
        upper,
        X=KINK_X[:, None],
        Xs=KINK_S[:, None],
        tl=tl,
    )
    return d, np.array([h_kink, 2.0, 0.0, 0.0])


def kink_reference(
    d: O.Design, theta: O.Arr, kind: KinkKind, feasible: bool
) -> tuple[O.Arr, O.Arr]:
    """Row log-likelihoods (R pexp values) and the mean-NLL gradient.

    Written from the model at β = γ = 0, where h(y) = θ0 (1 - y) + θ1 y,
    dh/dθ = (1 - y, y, x, 0.5 s h) and h' = θ1 - θ0. pexp clamps a censored
    endpoint at h = 0 (F = 0, S = 1 below the support). With ``feasible`` row
    0's endpoint at y = 0 is differentiated as the smooth extension
    F = 1 - e^{-h}, f = e^{-h}: an interval gets (-f(h_lo) dh_lo + f(h_hi)
    dh_hi) / (e^{-h_lo} - e^{-h_hi}), and log S = -h gets -dh. Otherwise that
    endpoint adds no derivative. Exact rows use log f = -h on the whole line,
    whatever ``feasible`` says.
    """

    def trafo(y: O.Arr) -> tuple[O.Arr, O.Arr]:
        h = theta[0] * (1 - y) + theta[1] * y
        return h, np.column_stack([1 - y, y, KINK_X, 0.5 * KINK_S * h])

    side = np.array([[feasible], [True]])  # row 1 is a regular row
    if kind == "interval":
        h_lo, J_lo = trafo(d.lower)
        h_hi, J_hi = trafo(d.upper)
        lo = np.maximum(h_lo, 0.0)
        ll = -lo + np.log(-np.expm1(-(h_hi - lo)))
        width = h_hi - h_lo
        smooth = (-J_lo + np.exp(-width)[:, None] * J_hi) / -np.expm1(-width)[:, None]
        score = np.where(side, smooth, J_hi / np.expm1(h_hi)[:, None])
    elif kind == "survival":
        h_lo, J_lo = trafo(d.lower)
        ll, score = -np.maximum(h_lo, 0.0), np.where(side, -J_lo, 0.0)
    else:
        h, J = trafo(d.exact)
        slope = theta[1] - theta[0]
        ll = -h + np.log(slope)
        score = -J + np.column_stack(
            [np.full((2, 2), [-1 / slope, 1 / slope]), np.zeros(2), 0.5 * KINK_S]
        )
        if kind == "truncated":  # minus log S at the left truncation bound
            h_t, J_t = trafo(cast(O.Arr, d.tl))
            ll = ll + np.maximum(h_t, 0.0)
            score = score + np.where(side, J_t, 0.0)
    return ll, -score.sum(axis=0) / d.W


@pytest.mark.parametrize("kind", KINK_KINDS)
@pytest.mark.parametrize("h_kink,feasible", KINK_POINTS)
def test_exponential_kink_derivative(
    kind: KinkKind, h_kink: float, feasible: bool
) -> None:
    """Values keep R pexp; inside the band the derivative is the feasible side's.

    That is the limit of the regular derivative just above the kink. Below the
    band a censored endpoint has the derivative of its flat pexp value. A
    truncation bound is the same survival term, so the same rule holds there;
    exact rows keep the full-line extension.
    """
    d, theta = kink_design(kind, h_kink)
    ll, grad = kink_reference(d, theta, kind, feasible)
    assert_allclose(O.row_loglik(d, theta), ll, rtol=0, atol=1e-15)

    def fun(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t)

    assert_allclose(O.grad_complex_step(fun, theta), grad, rtol=0, atol=1e-12)


def test_library_exact_normal_clipping_witness() -> None:
    """The library evaluates the exact normal NLL at h ≈ 40 as the oracle does.

    h at y = 0.5 is 40.5, past the former ±30 clip removed in #194.
    """
    from mltpy.basis import BernsteinBasis
    from mltpy.likelihood import negative_log_likelihood

    y = np.array([0.5])
    d = O.Design("normal", 1, (0.0, 1.0), y, y, y)
    t = np.array([40.0, 41.0])
    got = negative_log_likelihood(t, BernsteinBasis(1, (0.0, 1.0)), y)
    assert_allclose(cast(float, got), O.mean_nll(d, t), rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# Kink certificate: smooth part and kink-row Jacobian (ADR 0017, Decision 5)
# ---------------------------------------------------------------------------

type SmoothKind = Literal["shift", "scaled", "interaction", "truncated", "weighted"]
SMOOTH_KINDS: tuple[SmoothKind, ...] = (
    "shift",
    "scaled",
    "interaction",
    "truncated",
    "weighted",
)
SMOOTH_N, SMOOTH_EXACT = 40, 30  # rows 30..39 are censored on shift designs


def laplace_shift(
    rng: np.random.Generator,
    *,
    ns: int = 0,
    truncated: bool = False,
    weighted: bool = False,
    link: str = "laplace",
) -> tuple[O.Design, O.Arr]:
    """Order 3 on (0, 4): 30 exact rows, then 5 interval and 5 right-censored."""
    n, row = SMOOTH_N, np.arange(SMOOTH_N)
    y = rng.uniform(0.5, 3.5, n)
    exact = np.where(row < SMOOTH_EXACT, y, np.nan)
    lower = np.where(row < SMOOTH_EXACT, y, y - 0.3)
    upper = np.where(row < SMOOTH_EXACT, y, np.where(row < 35, y + 0.3, np.inf))
    tl = tu = None
    if truncated:
        tl = np.where(rng.uniform(size=n) < 0.7, lower - 0.4, -np.inf)
        bounded = np.isfinite(upper) & (rng.uniform(size=n) < 0.7)
        tu = np.where(bounded, upper + 0.4, np.inf)
    weights = None
    if weighted:
        weights = rng.uniform(0.2, 3.0, n)
        weights[[0, 3, 7, 32, 37]] = 0.0
    d = O.Design(
        link,
        3,
        (0.0, 4.0),
        exact,
        lower,
        upper,
        X=rng.normal(size=(n, 2)) * 0.5,
        Xs=rng.normal(size=(n, ns)) * 0.5 if ns else None,
        offset=rng.normal(size=n) * 0.1,
        weights=weights,
        tl=tl,
        tu=tu,
    )
    theta = np.concatenate(
        [np.sort(rng.normal(np.linspace(-2.0, 2.0, 4), 0.2)), [0.4, -0.3]]
    )
    return d, np.concatenate([theta, rng.normal(size=ns) * 0.3])


def laplace_interaction(
    rng: np.random.Generator, ns: int = 1
) -> tuple[O.InteractionDesign, O.Arr]:
    """The audit's interaction design on the Laplace base, two zero weights."""
    d, theta = interaction_case("bernstein", ns, True)
    d.link = "laplace"
    assert d.weights is not None
    d.weights[[2, 11]] = 0.0
    theta = theta + rng.normal(scale=0.1, size=theta.size)
    theta[: d.pq] = np.sort(theta[: d.pq].reshape(4, 3), axis=0).ravel()
    return d, theta


def smooth_case(
    kind: SmoothKind, seed: int
) -> tuple[O.Design | O.InteractionDesign, O.Arr, O.Arr]:
    """A design, an off-kink point and a random kink set of exact rows."""
    rng = np.random.default_rng(seed)
    d: O.Design | O.InteractionDesign
    if kind == "interaction":
        d, theta = laplace_interaction(rng)
        rows = len(d.a)
    else:
        d, theta = laplace_shift(
            rng,
            ns=1 if kind == "scaled" else 0,
            truncated=kind == "truncated",
            weighted=kind == "weighted",
        )
        rows = SMOOTH_EXACT
    kink = np.sort(rng.choice(rows, size=8, replace=False))
    return d, theta, kink


def total_nll(d: O.Design | O.InteractionDesign, theta: O.CArr) -> O.Scalar:
    return d.F(theta) if isinstance(d, O.InteractionDesign) else O.mean_nll(d, theta)


def kink_abs(d: O.Design | O.InteractionDesign, theta: O.Arr, kink: O.Arr) -> float:
    """sum_{i in kink} w_i |h_i| / W, with h written out from the model."""
    if isinstance(d, O.InteractionDesign):
        T = np.einsum("ij,ik->ijk", d.a[kink], d.bx[kink]).reshape(len(kink), -1)
        f = np.ones(len(kink))
        if d.Xs is not None:
            f = np.exp(0.5 * d.Xs[kink] @ theta[d.pq :])
        assert d.offset is not None
        h = (T @ theta[: d.pq]) * f + d.offset[kink]
    else:
        B, _ = O.bernstein(d.exact[kink], d.order, d.support)
        f = np.ones(len(kink))
        if d.Xs is not None:
            f = np.exp(0.5 * d.Xs[kink] @ theta[6:])
        assert d.X is not None and d.offset is not None
        h = (B @ theta[:4]) * f + d.X[kink] @ theta[4:6] + d.offset[kink]
    w = np.ones(len(kink)) if d.weights is None else d.weights[kink]
    return float(np.sum(w * np.abs(h)) / d.W)


@pytest.mark.parametrize("kind", SMOOTH_KINDS)
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_smooth_part_identity(kind: SmoothKind, seed: int) -> None:
    """F_smooth + sum w|h| / W = F off the kink, though F_smooth drops the term."""
    d, theta, kink = smooth_case(kind, seed)
    smooth = cast(float, O.mean_nll_smooth(d, theta, kink))
    abs_h = kink_abs(d, theta, kink)
    assert abs_h > 0
    assert_allclose(smooth + abs_h, total_nll(d, theta), rtol=1e-12, atol=0)
    mask = np.zeros(SMOOTH_N if isinstance(d, O.Design) else len(d.a), bool)
    mask[kink] = True
    assert O.mean_nll_smooth(d, theta, mask) == smooth


@pytest.mark.parametrize("link", O.LINKS)
@pytest.mark.parametrize("empty", ("tuple", "indices", "mask"))
def test_empty_kink_set_is_the_oracle(link: str, empty: str) -> None:
    """K = ∅ reproduces today's value and gradient bit for bit, on every link."""
    d, theta = laplace_shift(
        np.random.default_rng(5), ns=1, truncated=True, weighted=True, link=link
    )
    if link == "exponential":
        theta[:4] += 3.0  # inside the support, off the pexp kink
    kink: O.Kink = {
        "tuple": (),
        "indices": np.array([], dtype=np.int64),
        "mask": np.zeros(d.n, bool),
    }[empty]

    def smooth(t: O.CArr) -> O.Scalar:
        return O.mean_nll_smooth(d, t, kink)

    def full(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t)

    assert np.isfinite(full(theta))
    assert smooth(theta) == full(theta)
    grad = O.grad_complex_step if link in O.ANALYTIC else O.grad_richardson
    np.testing.assert_array_equal(grad(smooth, theta), grad(full, theta))


def test_empty_kink_set_is_the_interaction_oracle() -> None:
    d, theta = laplace_interaction(np.random.default_rng(6))

    def smooth(t: O.CArr) -> O.Scalar:
        return O.mean_nll_smooth(d, t, ())

    assert smooth(theta) == d.F(theta)
    np.testing.assert_array_equal(
        O.grad_richardson(smooth, theta), O.grad_richardson(d.F, theta)
    )


@pytest.mark.parametrize("seed", (0, 1, 2))
@pytest.mark.parametrize("weighted", (False, True))
@pytest.mark.parametrize("h_kink", (0.0, 1e-13, 1e-6))
def test_smooth_gradient_on_the_kink(seed: int, weighted: bool, h_kink: float) -> None:
    """At the kink, Richardson of F_smooth matches the closed form.

    Unscaled shift, exact rows: W F_smooth = sum_{i not in K} w_i |h_i|
    - sum_i w_i log h'_i + const, so W ∇F_smooth is
    sum_{i not in K} w_i sign(h_i) (B_i, X_i) - sum_i w_i (D_i / h'_i, 0).
    Rows off the kink sit at |h| >= 0.2, beyond the Richardson stencil. The
    kink rows sit at |h| = h_kink with alternating signs: within 1e-12 (the
    acceptance case), and at the widest activity threshold 1e-6, where
    Richardson of the full F is visibly wrong and the test discriminates (at
    h = 0 a central difference of |h| is 0 and cannot).
    """
    rng = np.random.default_rng(100 + seed)
    n, kink = 25, np.array([1, 4, 9, 16, 24])
    y = rng.uniform(0.5, 3.5, n)
    X = rng.normal(size=(n, 2)) * 0.5
    theta = np.concatenate(
        [np.sort(rng.normal(np.linspace(-2.0, 2.0, 4), 0.2)), [0.4, -0.3]]
    )
    B, D = O.bernstein(y, 3, (0.0, 4.0))
    J = np.column_stack([B, X])
    target = rng.choice((-1.0, 1.0), n) * rng.uniform(0.2, 1.0, n)
    target[kink] = h_kink * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    offset = target - J @ theta
    w = rng.uniform(0.2, 3.0, n) if weighted else None
    d = O.Design("laplace", 3, (0.0, 4.0), y, y, y, X=X, offset=offset, weights=w)
    assert np.all(
        np.abs(np.real(O.kink_h(d, theta, kink))) <= max(h_kink * 1.01, 1e-12)
    )
    off = np.setdiff1d(np.arange(n), kink)
    ww = np.ones(n) if w is None else w
    h = J @ theta + offset
    expected = (
        (ww[off] * np.sign(h[off])) @ J[off]
        - np.concatenate([(ww / (D @ theta[:4])) @ D, np.zeros(2)])
    ) / d.W

    def smooth(t: O.CArr) -> O.Scalar:
        return O.mean_nll_smooth(d, t, kink)

    def full(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t)

    assert_allclose(O.grad_richardson(smooth, theta), expected, rtol=1e-6, atol=1e-7)
    if h_kink >= 1e-6:
        # About h_kink / step per kink row: 7e-5 to 9e-5 on these seeds.
        full_error = np.max(np.abs(O.grad_richardson(full, theta) - expected))
        assert full_error > 1e-5


LAPLACE_H = (-800.0, -30.0, -1.0, -3e-4, -1e-12, 0.0, 1e-12, 3e-4, 1.0, 30.0, 800.0)


def laplace_tail(h: O.Arr) -> tuple[O.Arr, O.Arr]:
    """log F and (log F)' of the Laplace distribution, written branch by branch."""
    tail = 0.5 * np.exp(-np.abs(h))
    return (
        np.where(h <= 0, h - np.log(2.0), np.log1p(-tail)),
        np.where(h <= 0, 1.0, tail / (1.0 - tail)),
    )


def test_laplace_tail_complex_step_is_the_branch_derivative() -> None:
    """Censored Laplace terms: C¹ at h = 0, and analytic on either branch."""
    h = np.array(LAPLACE_H)
    value, slope = laplace_tail(h)
    step = 1e-30
    for fun, x, sign in ((O.logcdf, h, 1.0), (O.logsf, -h, -1.0)):
        assert_allclose(np.real(fun(x, "laplace")), value, rtol=1e-15, atol=0)
        got = np.imag(fun(x + 1j * step, "laplace")) / step
        assert_allclose(got, sign * slope, rtol=1e-14, atol=0)


def test_laplace_interval_complex_step_is_the_closed_form() -> None:
    """d log P / dh_hi = f(hi) / P and d log P / dh_lo = -f(lo) / P."""
    grid = np.array((-30.0, -1.0, -3e-4, 0.0, 3e-4, 1.0, 30.0))
    lo, hi = (a.ravel() for a in np.meshgrid(grid, grid))
    lo, hi = lo[lo < hi], hi[lo < hi]
    same = lo * hi >= 0
    inner = np.where(np.abs(lo) < np.abs(hi), np.abs(lo), np.abs(hi))
    P = np.where(
        same,
        -0.5 * np.exp(-inner) * np.expm1(-(hi - lo)),
        -0.5 * (np.expm1(lo) + np.expm1(-hi)),
    )
    step = 1e-30
    d_lo = np.imag(O.log_interval(lo + 1j * step, hi + 0j, "laplace")) / step
    d_hi = np.imag(O.log_interval(lo + 0j, hi + 1j * step, "laplace")) / step
    assert_allclose(d_lo, -0.5 * np.exp(-np.abs(lo)) / P, rtol=1e-11, atol=1e-25)
    assert_allclose(d_hi, 0.5 * np.exp(-np.abs(hi)) / P, rtol=1e-11, atol=1e-25)


@pytest.mark.parametrize("kind", SMOOTH_KINDS)
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_smooth_gradient_agrees_with_small_step_richardson(
    kind: SmoothKind, seed: int
) -> None:
    """Every design kind: the complex step against a stencil too short to matter."""
    d, theta, _ = smooth_case(kind, seed)
    every = (
        np.ones(len(d.a), bool)
        if isinstance(d, O.InteractionDesign)
        else np.isfinite(d.exact)
    )

    def smooth(t: O.CArr) -> O.Scalar:
        return O.mean_nll_smooth(d, t, every)

    got = O.grad_nll_smooth(d, theta, every)
    assert_allclose(got, O.grad_richardson(smooth, theta, 1e-5), rtol=0, atol=2e-9)


C1Kind = Literal["trunc_left", "trunc_right", "trunc_both", "right", "left", "interval"]
C1_KINDS: tuple[C1Kind, ...] = (
    "trunc_left",
    "trunc_right",
    "trunc_both",
    "right",
    "left",
    "interval",
)


def c1_kink_design(kind: C1Kind, h_c1: float) -> tuple[O.Design, O.Arr, O.Arr]:
    """Two exact rows on h = 0 and one term with an endpoint at h = ``h_c1``.

    Order 1 on (0, 1) with θ = (-1, 1), so h0(y) = 2y - 1 and the offsets place
    every h. Returns the design, θ and the gradient of F_smooth over the exact
    rows, in closed form.
    """
    theta = np.array([-1.0, 1.0])
    exact = np.array([0.3, 0.7, 0.5])
    lower, upper = exact.copy(), exact.copy()
    tl, tu = np.full(3, -np.inf), np.full(3, np.inf)
    offset = np.array([0.4, -0.4, 0.0])
    end = 0.4  # the endpoint placed at h_c1; h0(0.4) = -0.2
    offset[2] = h_c1 + 0.2
    if kind.startswith("trunc"):
        if kind != "trunc_right":
            tl[2] = end
        if kind == "trunc_right":
            exact[2] = lower[2] = upper[2] = 0.2
            tu[2] = end
        if kind == "trunc_both":
            tu[2] = 0.9
    else:
        exact[2] = np.nan
        lower[2] = -np.inf if kind == "left" else end
        upper[2] = {"right": np.inf, "left": end, "interval": 0.8}[kind]
    w = np.array([8.0, 8.0, 1.0])
    d = O.Design(
        "laplace", 1, (0.0, 1.0), exact, lower, upper,
        offset=offset, weights=w, tl=tl, tu=tu,
    )  # fmt: skip

    def row(y: float) -> O.Arr:
        return np.array([1.0 - y, y])

    def density(y: float) -> float:
        return float(0.5 * np.exp(-abs(2 * y - 1 + offset[2])))

    def cdf(y: float) -> float:
        h = 2 * y - 1 + offset[2]
        return float(0.5 * np.exp(h) if h <= 0 else 1 - 0.5 * np.exp(-h))

    # -log h' of each exact row, h' = θ1 - θ0 = 2.
    grad = np.zeros(2)
    for i in np.flatnonzero(np.isfinite(exact)):
        grad -= w[i] * np.array([-1.0, 1.0]) / 2.0
    a, b = (tl[2], tu[2]) if kind.startswith("trunc") else (lower[2], upper[2])
    F_a, F_b = (cdf(a) if a > -np.inf else 0.0), (cdf(b) if b < np.inf else 1.0)
    score = np.zeros(2)
    if b < np.inf:
        score += density(b) * row(b) / (F_b - F_a)
    if a > -np.inf:
        score -= density(a) * row(a) / (F_b - F_a)
    # A truncation correction enters the NLL with +log P, a censored term -log P.
    grad += score if kind.startswith("trunc") else -score
    return d, theta, grad / d.W


@pytest.mark.parametrize("kind", C1_KINDS)
@pytest.mark.parametrize("h_c1", (-3e-4, -1e-9, 0.0, 1e-9, 3e-4))
def test_smooth_gradient_beside_c1_kinks(kind: C1Kind, h_c1: float) -> None:
    """A censoring or truncation endpoint near h = 0 costs no accuracy (#277).

    The term is C¹ there with a jump in its second derivative. A central
    difference whose stencil crosses it errs by O(step); a complex step stays
    at θ. Richardson at 1e-3 is the rule it replaces.
    """
    d, theta, expected = c1_kink_design(kind, h_c1)
    exact = np.isfinite(d.exact)

    def smooth(t: O.CArr) -> O.Scalar:
        return O.mean_nll_smooth(d, t, exact)

    assert_allclose(O.grad_nll_smooth(d, theta, exact), expected, rtol=0, atol=1e-14)
    if abs(h_c1) == 3e-4:
        old = np.max(np.abs(O.grad_richardson(smooth, theta) - expected))
        assert 2e-7 < old < 1e-4


def test_smooth_gradient_refuses_an_abs_term_left_in() -> None:
    """A complex step loses the derivative of |h|, so every such row must go."""
    d, theta = laplace_shift(np.random.default_rng(12), weighted=True)
    rows = np.flatnonzero(np.isfinite(d.exact))
    assert d.weights is not None
    assert d.weights[0] == 0.0  # a zero-weight row may stay out of the set
    O.grad_nll_smooth(d, theta, rows[1:])
    with pytest.raises(ValueError, match=r"exact rows \[1\].*outside the kink set"):
        O.grad_nll_smooth(d, theta, np.delete(rows, 1))
    inter, t = laplace_interaction(np.random.default_rng(13))
    with pytest.raises(ValueError, match="outside the kink set"):
        O.grad_nll_smooth(inter, t, ())
    d.link = "normal"
    with pytest.raises(ValueError, match="Laplace base, received link 'normal'"):
        O.grad_nll_smooth(d, theta, ())


@pytest.mark.parametrize("ns", (0, 1, 2))
def test_shift_kink_jacobian_closed_form(ns: int) -> None:
    """∇h = (B_i f_i, X_i, 0.5 Xs_i (B_i θ_b) f_i), f_i = exp(0.5 Xs_i γ)."""
    d, theta = laplace_shift(
        np.random.default_rng(7), ns=ns, truncated=True, weighted=True
    )
    kink = np.array([0, 5, 12, 29])  # row 0 has zero weight
    B, _ = O.bernstein(d.exact[kink], 3, (0.0, 4.0))
    assert d.X is not None and d.offset is not None
    f = np.ones(4) if d.Xs is None else np.exp(0.5 * d.Xs[kink] @ theta[6:])
    blocks = [B * f[:, None], d.X[kink]]
    if d.Xs is not None:
        blocks.append(0.5 * d.Xs[kink] * ((B @ theta[:4]) * f)[:, None])
    h = (B @ theta[:4]) * f + d.X[kink] @ theta[4:6] + d.offset[kink]
    assert_allclose(np.real(O.kink_h(d, theta, kink)), h, rtol=1e-14, atol=1e-15)
    assert_allclose(
        O.kink_jacobian(d, theta, kink),
        np.column_stack(blocks),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("ns", (0, 1))
def test_interaction_kink_jacobian_closed_form(ns: int) -> None:
    """∇h = ((a_i ⊗ b_i) f_i, 0.5 Xs_i g_i f_i), g_i = a_i Θ b_iᵀ."""
    d, theta = laplace_interaction(np.random.default_rng(8), ns)
    kink = np.array([2, 17, 40, 59])  # row 2 has zero weight
    T = np.einsum("ij,ik->ijk", d.a[kink], d.bx[kink]).reshape(4, -1)
    g = T @ theta[: d.pq]
    f = np.ones(4) if d.Xs is None else np.exp(0.5 * d.Xs[kink] @ theta[d.pq :])
    blocks = [T * f[:, None]]
    if d.Xs is not None:
        blocks.append(0.5 * d.Xs[kink] * (g * f)[:, None])
    assert_allclose(
        O.kink_jacobian(d, theta, kink),
        np.column_stack(blocks),
        rtol=1e-12,
        atol=1e-12,
    )


def test_empty_kink_jacobian() -> None:
    d, theta = laplace_shift(np.random.default_rng(9), ns=1)
    assert O.kink_jacobian(d, theta, ()).shape == (0, theta.size)


@pytest.mark.parametrize("kind", ("shift", "interaction"))
def test_zero_weight_rows_contribute_nothing(kind: str) -> None:
    """In the kink set or out of it, as if the row were not in the data."""
    rng = np.random.default_rng(10)
    d: O.Design | O.InteractionDesign
    reduced: O.Design | O.InteractionDesign
    if kind == "shift":
        d, theta = laplace_shift(rng, weighted=True)
        assert d.weights is not None and d.X is not None and d.offset is not None
        keep = d.weights > 0
        reduced = O.Design(
            d.link,
            d.order,
            d.support,
            d.exact[keep],
            d.lower[keep],
            d.upper[keep],
            X=d.X[keep],
            offset=d.offset[keep],
            weights=d.weights[keep],
        )
        zero = np.flatnonzero(~keep & np.isfinite(d.exact))
    else:
        d, theta = laplace_interaction(rng)
        assert d.weights is not None and d.Xs is not None and d.offset is not None
        keep = d.weights > 0
        reduced = O.InteractionDesign(
            d.link,
            d.a[keep],
            d.ad[keep],
            d.bx[keep],
            d.Xs[keep],
            d.offset[keep],
            d.weights[keep],
        )
        zero = np.flatnonzero(~keep)
    assert zero.size >= 2
    live = np.array([5, 10, 20])
    without = O.mean_nll_smooth(d, theta, live)
    assert O.mean_nll_smooth(d, theta, np.sort(np.r_[live, zero])) == without
    reduced_kink = np.searchsorted(np.flatnonzero(keep), live)
    assert_allclose(
        without, O.mean_nll_smooth(reduced, theta, reduced_kink), rtol=1e-14, atol=0
    )


@pytest.mark.parametrize(
    "kink,link,error,match",
    [
        ([3], "normal", ValueError, "Laplace base"),
        ([SMOOTH_EXACT + 1], "laplace", ValueError, "must be exact"),
        ([SMOOTH_N], "laplace", ValueError, r"\[0, 40\)"),
        ([-1], "laplace", ValueError, r"\[0, 40\)"),
        ([2, 2], "laplace", ValueError, "unique"),
        ([[1, 2]], "laplace", ValueError, "1-d"),
        (np.ones(3, bool), "laplace", ValueError, r"shape \(40,\)"),
        ([0.5], "laplace", TypeError, "integer indices or a boolean mask"),
    ],
)
def test_kink_set_errors(
    kink: O.Kink, link: str, error: type[Exception], match: str
) -> None:
    d, theta = laplace_shift(np.random.default_rng(11), link=link)
    with pytest.raises(error, match=match):
        O.mean_nll_smooth(d, theta, kink)
    with pytest.raises(error, match=match):
        O.kink_jacobian(d, theta, kink)
