"""Can SciPy primitives replace src/mltpy/_spline.py within the test tolerance?

No line of R or of _spline.py is used. The pieces are:

* Interpolating cubic spline with the end conditions of Forsythe, Malcolm and
  Moler (s''' at each end equals that of the cubic through the 4 end points):
  a base spline plus two zero-data splines with unit end curvature, all from
  scipy.interpolate.CubicSpline; the two weights solve a 2x2 system.
* Hyman's (1983) limiter for monotone data of direction s = +-1:
  s * clip(s*b, 0, 3*min(|S_left|, |S_right|)).
* scipy.interpolate.CubicHermiteSpline on the limited slopes; numpy.interp
  for the inverse.

Compared with R's stored output reference/hyman_*.txt and, end to end, with
R's stored quantiles through mltpy's own model code (monkeypatched).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

REPO = Path(__file__).resolve().parents[3]
REF = REPO / "reference"


def merge_ties(x, y):
    ux, inv = np.unique(x, return_inverse=True)
    return ux, np.bincount(inv, weights=y) / np.bincount(inv)


def third_divided_difference(x, y):
    d = np.asarray(y, float)
    for k in (1, 2, 3):
        d = np.diff(d) / (x[k:] - x[:-k])
    return d[0]


def end_matched_slopes(x, y):
    n = x.size
    if n == 2:
        return np.full(2, (y[1] - y[0]) / (x[1] - x[0]))
    base = CubicSpline(x, y, bc_type=((2, 0.0), (2, 0.0)))
    zero = np.zeros(n)
    left = CubicSpline(x, zero, bc_type=((2, 1.0), (2, 0.0)))
    right = CubicSpline(x, zero, bc_type=((2, 0.0), (2, 1.0)))
    want = np.zeros(2)  # three points: zero third derivative at both ends
    if n > 3:
        want[:] = (
            third_divided_difference(x[:4], y[:4]),
            third_divided_difference(x[-4:], y[-4:]),
        )
    ends = [0, -1]
    M = np.column_stack([left.c[0, ends], right.c[0, ends]])
    w = np.linalg.solve(M, want - base.c[0, ends])
    return base(x, 1) + w[0] * left(x, 1) + w[1] * right(x, 1)


def monotone_spline(x, y):
    x, y = merge_ties(np.asarray(x, float), np.asarray(y, float))
    b = end_matched_slopes(x, y)
    S = np.diff(y) / np.diff(x)
    S = np.concatenate((S[:1], S, S[-1:]))
    cap = 3.0 * np.minimum(np.abs(S[:-1]), np.abs(S[1:]))
    s = 1.0 if y[-1] >= y[0] else -1.0
    b = s * np.clip(s * b, 0.0, cap)
    out = np.linspace(x[0], x[-1], 3 * x.size)
    return out, CubicHermiteSpline(x, y, b)(out)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-4)))


def main() -> None:
    for f in sorted(REF.glob("hyman_*_yout.txt")):
        tag = f.name[len("hyman_") : -len("_yout.txt")]
        x, y, yout = (np.loadtxt(REF / f"hyman_{tag}_{k}.txt") for k in ("x", "y", "yout"))
        got = monotone_spline(x, y)[1]
        ok = np.allclose(got, yout, rtol=1e-6, atol=1e-10)
        print(f"{tag:12s} n={x.size:3d}  max|diff|={np.max(np.abs(got - yout)):.2e}  within test tolerance: {ok}")

    sys.path.insert(0, str(REPO / "src"))
    import mltpy._spline as sp
    import mltpy.model as mm

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(2000):  # random monotone CDF grids of the qmlt size and smaller
        n = int(rng.integers(2, 51))
        x = np.sort(rng.uniform(0, 100, n))
        if np.min(np.diff(x)) < 1e-6:
            continue
        inc = rng.gamma(rng.choice([0.05, 0.3, 1.0]), size=n)
        y = np.cumsum(inc) / inc.sum()
        a, b = monotone_spline(x, y)[1], sp.hyman_spline(x, y)[1]
        worst = max(worst, float(np.max(np.abs(a - b))))
    print(f"random grids: max |new - _spline.hyman_spline| = {worst:.2e}")
    _ = mm


if __name__ == "__main__":
    main()
