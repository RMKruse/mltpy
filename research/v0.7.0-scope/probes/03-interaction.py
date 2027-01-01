"""Probe 03-interaction: tests and effect measures on InteractionBasis models.

A  Shift term of a stratified model from the interaction fit alone: the pinned
   refit at beta = b is an interaction fit with ``offset = b * trt``.
B  PI, OVL and ROC of a non-proportional model by quadrature, delta-method SE.
C  Rao and LR test of "no interaction" (proportional odds).
D  Scaled model: quadrature against the binormal closed form.
E  Simulation: coverage of the PI interval, size of the LR and Rao tests.
Run: PYTHONPATH=src .venv/bin/python 03-interaction.py <refdir> [replicates]
"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import chi2, logistic, norm

from mltpy import (
    BernsteinBasis,
    BoxCox,
    Colr,
    InteractionBasis,
    OneHotBasis,
    OptimizerConfig,
    anova,
    hessian,
    score_matrix,
)

warnings.simplefilter("ignore")
ref_dir = Path(sys.argv[1])
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
raw = np.genfromtxt(ref_dir / "data.csv", delimiter=",", names=True)
a, b = (float(v) for v in (ref_dir / "support.txt").read_text().split())
ref: dict[str, list[float]] = {}
with open(ref_dir / "interaction.csv") as fh:
    for row in csv.DictReader(fh):
        ref.setdefault(row["what"], []).append(float(row["value"]))
y, trt, s = raw["y"], raw["trt"], raw["s"]
cfg = OptimizerConfig(random_state=0)


def show(q, x, r):
    print(f"{q:<34}{x:>18.10f}{r:>18.10f}{abs(x / r - 1):>10.1e}")


print(f"{'quantity':<34}{'mltpy':>18}{'R':>18}{'rel':>10}")


# --- A: stratified shift from interaction fits with an offset ---------------
def strat(v):
    m = Colr((a, b), optimizer_config=cfg, interacting=OneHotBasis(2))
    return m.fit(y, X=s, offset=v * trt)


def score(v):
    """Z in R's sign, SE of beta, and minus the residuals wrt h, at beta = v."""
    m = strat(v)
    D = m.basis.evaluate(y, s)
    F = expit(D @ m.theta_ + v * trt)
    r, d = 2 * F - 1, 2 * F * (1 - F)  # -l'(h), -l''(h) of the logistic
    c = D.T @ (d * trt)
    info = d @ trt**2 - c @ np.linalg.solve(m.hessian_, c)
    return (r @ trt) / np.sqrt(info), 1 / np.sqrt(info), r


est = brentq(lambda v: score(v)[0], -3, 1, xtol=1e-12)
show("A beta-hat (root of the score)", est, ref["A.coef"][0])
show("A SE", score(est)[1], ref["A.se"][0])
z0, _, r0 = score(0.0)
show("A score Z", z0, ref["A.Z"][0])
for i, q in enumerate(norm.ppf([0.025, 0.975])):
    show("A score CI (root)", brentq(lambda v: score(v)[0] - q, -3, 1, xtol=1e-12), ref["A.ci"][i])
num = den = 0.0
for k in (0, 1):
    r, g = r0[s == k], trt[s == k]
    num += r @ g - r.mean() * g.sum()
    den += r.var() * (r.size * (g @ g) - g.sum() ** 2) / (r.size - 1)
show("A blocked permutation Z", num / np.sqrt(den), ref["A.permZ"][0])


# --- B: effect measures of h(y | trt) by quadrature --------------------------
class Pair:
    """h, h' of two profiles on [a, b], continued linearly as R does."""

    def __init__(self, h, lo, hi):
        self.h, self.lo, self.hi = h, lo, hi
        self.ends = [h(np.array([v])) for v in (lo, hi)]

    def __call__(self, v):
        v = np.atleast_1d(v)
        c = np.clip(v, self.lo, self.hi)
        h0, d0, h1, d1 = self.h(c)
        return h0 + d0 * (v - c), d0, h1 + d1 * (v - c), d1


GL = np.polynomial.legendre.leggauss(400)


def pi_ovl(pair, dist):
    """P(Y1 <= Y0) and the overlap of the two conditional densities."""
    lo, hi = pair.lo, pair.hi
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    h0, d0, h1, _ = pair(mid + half * GL[0])
    val = half * GL[1] @ (dist.cdf(h1) * dist.pdf(h0) * d0)
    for lim, sg in ((lo, -1), (hi, 1)):

        def f(t, lim=lim, sg=sg):
            h0, d0, h1, _ = pair(lim + sg * t)
            return (dist.cdf(h1) * dist.pdf(h0) * d0)[0]

        val += quad(f, 0, np.inf, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
    w = hi - lo
    gr = np.linspace(lo - w, hi + w, 6001)

    def delta(v):
        h0, d0, h1, d1 = pair(v)
        return dist.pdf(h1) * d1 - dist.pdf(h0) * d0

    dg = delta(gr)
    k = np.flatnonzero(np.diff(np.sign(dg)) != 0)
    x0 = np.array([brentq(lambda v: delta(v)[0], gr[i], gr[i + 1], xtol=1e-13) for i in k])
    h0, _, h1, _ = pair(x0) if x0.size else (np.empty(0),) * 4
    gap = np.concatenate([[0.0], dist.cdf(h1) - dist.cdf(h0), [0.0]])
    return val, 1 - np.abs(np.diff(gap)).sum() / 2, x0


def pair_of(theta, basis):
    p = theta.reshape(basis.n_y_params, basis.n_x_params)

    def h(v):
        A, dA = basis.y_basis.evaluate_with_derivative(v)
        return A @ p[:, 0], dA @ p[:, 0], A @ p[:, 1], dA @ p[:, 1]

    return Pair(h, *basis.support)


def pi_grad(theta, basis, dist):
    """d PI / d vec(Theta): int f(h1) f(h0) [h0' dh1 - h1' dh0] dy on [a, b]."""
    pair = pair_of(theta, basis)
    half = (pair.hi - pair.lo) / 2
    v = pair.lo + half * (1 + GL[0])
    h0, d0, h1, d1 = pair(v)
    A = basis.y_basis.evaluate(v)
    w = half * GL[1] * dist.pdf(h1) * dist.pdf(h0)
    return np.column_stack([-(A.T @ (w * d1)), A.T @ (w * d0)]).ravel()


mi = Colr((a, b), optimizer_config=cfg, interacting=OneHotBasis(2)).fit(y, X=trt)
show("B loglik", mi.result_.log_likelihood, ref["B.loglik"][0])
pi, ovl, x0 = pi_ovl(pair_of(mi.theta_, mi.basis), logistic)
show("B PI = P(Y_B <= Y_A)", pi, ref["B.PI"][0])
show("B OVL", ovl, ref["B.OVL"][0])
at_r = pi_ovl(pair_of(np.array(ref["B.theta"]).reshape(2, -1).T.ravel(), mi.basis), logistic)
show("B PI at R's coefficients", at_r[0], ref["B.PI"][0])
show("B OVL at R's coefficients", at_r[1], ref["B.OVL"][0])
g = pi_grad(mi.theta_, mi.basis, logistic)
fd = np.array([
    (pi_ovl(pair_of(mi.theta_ + e, mi.basis), logistic)[0]
     - pi_ovl(pair_of(mi.theta_ - e, mi.basis), logistic)[0]) / 2e-5
    for e in 1e-5 * np.eye(mi.theta_.size)
])
V = mi.vcov()
print(f"B delta SE {np.sqrt(g @ V @ g):.8f}, with a finite-difference gradient "
      f"{np.sqrt(fd @ V @ fd):.8f} (the closed form omits the two tails)")

# --- C: is the interaction needed? ------------------------------------------
def rao(shift, y, trt, lo, hi):
    ib = InteractionBasis(BernsteinBasis(6, (lo, hi)), OneHotBasis(2))
    tb, be = shift.theta_[:7], shift.theta_[7]
    th = np.column_stack([tb, tb + be]).ravel()
    S = score_matrix(th, ib, y, trt, base_distribution="logistic").sum(axis=0)
    H = hessian(th, ib, y, trt, base_distribution="logistic")
    return S @ np.linalg.solve(H, S)


sh = Colr((a, b), optimizer_config=cfg).fit(y, X=trt[:, None])
show("C Rao statistic", rao(sh, y, trt, a, b), ref["C.rao"][0])
show("C LR statistic", anova(sh, mi).deviance[1], ref["C.lr"][0])
print("C binding monotonicity rows in the shift fit:",
      int(np.sum(np.diff(sh.theta_[:7]) < 1e-6)))

# --- D: scaled model, binormal closed form -----------------------------------
t1 = trt[:, None]
ms = BoxCox((a, b), optimizer_config=cfg, scaling=t1).fit(y, X=t1)
tb, be, ga = ms.theta_[:7], ms.theta_[7], ms.gamma_[0]
sc, bb = np.exp(0.5 * ga), BernsteinBasis(6, (a, b))


def hs(v):
    A, dA = bb.evaluate_with_derivative(v)
    return A @ tb, dA @ tb, sc * (A @ tb) + be, sc * (dA @ tb)


q = pi_ovl(Pair(hs, a, b), norm)
show("D scaled PI vs closed form", q[0], norm.cdf(be / np.sqrt(1 + sc**2)))

# --- E: simulation ------------------------------------------------------------
rng = np.random.default_rng(0)
n = 200
grp = np.repeat([0.0, 1.0], n // 2)
z = np.linspace(-40, 40, 400001)
true = np.trapezoid(logistic.cdf((z - 0.8) / 1.6) * logistic.pdf(z), z)
print(f"\nE {reps} replicates, n = {n}; true PI {true:.4f}")
hit, lr_p, rao_p, bind, ses, pis = 0, [], [], 0, [], []
for _ in range(reps):
    e = rng.logistic(size=n)
    y1 = np.where(grp == 1, 0.8 + 1.6 * e, e)
    lo, hi = y1.min() - 0.05, y1.max() + 0.05
    m = Colr((lo, hi), optimizer_config=cfg, interacting=OneHotBasis(2)).fit(y1, X=grp)
    v = pi_ovl(pair_of(m.theta_, m.basis), logistic)[0]
    g = pi_grad(m.theta_, m.basis, logistic)
    try:
        se = np.sqrt(g @ m.vcov() @ g) / (v * (1 - v))
        c = expit(np.log(v / (1 - v)) + norm.ppf(0.975) * se * np.array([-1, 1]))
        hit += c[0] <= true <= c[1]
        ses.append(se * v * (1 - v))
        pis.append(v)
    except RuntimeError:
        pass
    y0 = np.where(grp == 1, 0.8 + e, e)  # proportional odds hold
    lo, hi = y0.min() - 0.05, y0.max() + 0.05
    m1 = Colr((lo, hi), optimizer_config=cfg).fit(y0, X=grp[:, None])
    m2 = Colr((lo, hi), optimizer_config=cfg, interacting=OneHotBasis(2)).fit(y0, X=grp)
    bind += bool(np.any(np.diff(m1.theta_[:7]) < 1e-6))
    lr_p.append(anova(m1, m2).p_value[1])
    rao_p.append(chi2.sf(rao(m1, y0, grp, lo, hi), 6))
lr_p, rao_p = np.array(lr_p), np.array(rao_p)
print(f"  PI interval (logit scale, delta method): coverage {hit}/{len(ses)}, "
      f"mean SE {np.mean(ses):.4f}, SD of PI {np.std(pis):.4f}")
print(f"  shift fits with a binding monotonicity row: {bind}/{reps}")
print(f"  size at 5 %: LR (anova, 6 df) {np.mean(lr_p < 0.05):.3f}, "
      f"Rao (observed information) {np.mean(rao_p < 0.05):.3f}, NaN {np.isnan(rao_p).sum()}")
