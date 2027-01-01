"""Pins, a profile interval for β, and an additive x-basis, on the prototype design.

Pins: SLSQP over the free coordinates, then mltpy's gate with the pins as equality
rows (what FitRows.shift does). References printed by 02-r-fixed-profile.R.
Additive x-basis b(x) = (1, u, w): monotone on the box [min, max]^2 iff every corner
row v satisfies (D ⊗ v) vec(Θ) >= 0, since h' is linear in each covariate.

Run: as 02-prototype-parity.py, on the outdir of 02-r-interaction-likelihoods.R.
"""

import sys
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

from mltpy._convergence import verify
from mltpy.basis import BernsteinBasis
from mltpy.constraints import ConstraintMatrices
from mltpy.likelihood import _get_dist

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")


def solve(d, dist, A, pins, start):
    m, W = A.shape[1], d.n
    free = np.setdiff1d(np.arange(m), list(pins))
    full = np.zeros(m)
    for k, v in pins.items():
        full[k] = v

    def at(z):
        t = full.copy()
        t[free] = z
        return t

    def fun(z):
        try:
            v, g = d.nll_and_grad(at(z), dist)
        except ValueError:
            return 1e10, np.zeros(len(free))
        return v / W, g[free] / W

    cons = [{"type": "ineq", "fun": lambda z: A @ at(z), "jac": lambda z: A[:, free]}]
    z = start[free]
    for _ in range(3):
        z = minimize(fun, z, jac=True, method="SLSQP", constraints=cons,
                     options=dict(maxiter=2000, ftol=1e-15)).x
    t = at(z)
    C = np.eye(m)[list(pins)].reshape(len(pins), m)
    keep = np.any(A[:, free] != 0, axis=1)
    cm = ConstraintMatrices(A_ineq=A[keep], b_ineq=np.zeros(keep.sum()), C_eq=C,
                            d_eq=np.array(list(pins.values()), float))
    v, g = d.nll_and_grad(t, dist)
    return -v, t, verify(t, v, g / W, cm, start)["verdict"]


out = Path(sys.argv[1])
p, q = 6, 3
D = np.kron(np.diff(np.eye(p), axis=0), np.eye(q))
lin = np.outer(np.linspace(-3, 1, p), np.ones(q)).ravel()

j, y, ib, x, Xd, Xs, cens = Q.load(out / "right_shift_mev.json")
dist = _get_dist("min_extreme_value")
d = P.RowDesign.build(ib, y, x, X_shift=Xd, censoring=cens)
A = np.hstack([D, np.zeros((len(D), 1))])
s0 = np.append(lin, 0.0)
hat, th, v = solve(d, dist, A, {}, s0)
print(f"free                        ell {hat:.7f} {v}   beta {th[-1]:.7f}")
for tag, pins, st in (("Theta[0,a] = -4 ", {0: -4.0}, s0), ("Theta[2,b] = 0.2", {2 * q + 1: 0.2}, s0),
                      ("beta = 0        ", {18: 0.0}, s0)):
    ll, _, v = solve(d, dist, A, pins, st)
    print(f"pin {tag}        ell {ll:.7f} {v}")


def f(b):
    return 2 * (hat - solve(d, dist, A, {18: b}, np.append(th[:-1], b))[0]) - chi2.ppf(0.95, 1)


print(f"profile 95% interval of beta  [{brentq(f, th[-1] - 1, th[-1], xtol=1e-9):.7f}, "
      f"{brentq(f, th[-1], th[-1] + 1, xtol=1e-9):.7f}]")

# additive x-basis -----------------------------------------------------------------
j, y, _, _, _, _, cens = Q.load(out / "exact_normal.json")
u = np.loadtxt(out / "xb_u.txt")
w = np.loadtxt(out / "xb_w.txt")
su = lambda a: (a - a.min()) / np.ptp(a)  # noqa: E731
Bx = np.column_stack([np.ones(len(u)), su(u), su(w)])
yb = BernsteinBasis(5, (0.0, 10.0))


def kron(a, idx):
    return np.einsum("ij,ik->ijk", a, Bx[idx.astype(int)]).reshape(len(a), -1)


ibx = SimpleNamespace(
    n_params=18, y_basis=yb, _coerce_x=lambda X: X,
    evaluate=lambda yy, i: kron(yb.evaluate(yy), i),
    evaluate_with_derivative=lambda yy, i: tuple(kron(m, i) for m in yb.evaluate_with_derivative(yy)))
dist = _get_dist("normal")
d = P.RowDesign.build(ibx, y, np.arange(len(u), dtype=float), censoring=cens)
corners = np.array([(1.0, a, b) for a, b in product((0, 1), (0, 1))])
start = np.outer(np.linspace(-3, 3, p), [1.0, 0, 0]).ravel()
for tag, V in (("4 corners   ", corners), ("column-wise ", np.eye(3))):
    ll, t, v = solve(d, dist, np.kron(np.diff(np.eye(p), axis=0), V), {}, start)
    print(f"additive ~ u + w, {tag} ell {ll:.7f} {v}")
