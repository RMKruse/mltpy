"""Probe 03-calibration: intervals for PI and OVL, and the size of LR and Rao.

Jobs (independent, run them in parallel):
  cover <design> <reps>  coverage of 95 % delta-method intervals on the logit
                         scale, for PI and OVL of an interaction fit, order 6
  size <reps>            rejection rate at 5 % of "no interaction" tests under
                         proportional odds, by order of the response basis
Run: PYTHONPATH=src .venv/bin/python 03-calibration.py <job> ...
"""

import sys
import warnings

import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2, gumbel_l, logistic, norm

from mltpy import (
    MLT,
    BernsteinBasis,
    ConditionalTransformationModel,
    InteractionBasis,
    OneHotBasis,
    OptimizerConfig,
    anova,
    hessian,
    score_matrix,
)

warnings.simplefilter("ignore")
CFG = OptimizerConfig(random_state=0)
NODE, WT = np.polynomial.legendre.leggauss(400)

# base distribution, scipy law, location and scale of group 1 (group 0: 0, 1), n
DESIGNS = {
    "logistic-ls": ("logistic", logistic, 0.8, 1.6, 200),
    "normal-small": ("normal", norm, 0.3, 1.0, 100),
    "gompertz-strong": ("min_extreme_value", gumbel_l, 2.0, 0.6, 200),
    "normal-null": ("normal", norm, 0.0, 1.0, 200),
}


def effects(h0, d0, h1, d1, A, w, dist):
    """PI and OVL on [a, b] with their gradients wrt (theta_0, theta_1)."""
    f0, f1 = dist.pdf(h0), dist.pdf(h1)
    pi = w @ (dist.cdf(h1) * f0 * d0) + dist.cdf(h0[0]) * dist.cdf(h1[0])
    gpi = np.concatenate([-(A.T @ (w * f0 * f1 * d1)), A.T @ (w * f0 * f1 * d0)])
    dg = f1 * d1 - f0 * d0
    k = np.flatnonzero(np.diff(np.sign(dg)) != 0)
    gap = np.concatenate([[0.0], (dist.cdf(h1) - dist.cdf(h0))[k], [0.0]])
    s = np.sign(np.diff(gap))
    c = -0.5 * (s[:-1] - s[1:])
    gov = np.concatenate([-(A[k].T @ (c * f0[k])), A[k].T @ (c * f1[k])])
    return pi, gpi, 1 - np.abs(np.diff(gap)).sum() / 2, gov


def cover(design, reps):
    base, dist, mu, sg, n = DESIGNS[design]
    z = np.linspace(-60, 60, 1200001)
    tpi = np.trapezoid(dist.cdf((z - mu) / sg) * dist.pdf(z), z)
    tov = np.trapezoid(np.minimum(dist.pdf((z - mu) / sg) / sg, dist.pdf(z)), z)
    rng = np.random.default_rng(1)
    g = np.repeat([0.0, 1.0], n // 2)
    hit, est, refused = np.zeros(2), [], 0
    for _ in range(reps):
        e = dist.rvs(size=n, random_state=rng)
        y = np.where(g == 1, mu + sg * e, e)
        sup = (y.min() - 0.05, y.max() + 0.05)
        ib = InteractionBasis(BernsteinBasis(6, sup), OneHotBasis(2))
        m = ConditionalTransformationModel(ib, base_distribution=base, optimizer_config=CFG)
        m.fit(y, X=g)
        th = m.theta_.reshape(7, 2)
        half = (sup[1] - sup[0]) / 2
        A, dA = ib.y_basis.evaluate_with_derivative(sup[0] + half * (1 + NODE))
        pi, gp, ov, go = effects(
            A @ th[:, 0], dA @ th[:, 0], A @ th[:, 1], dA @ th[:, 1], A, half * WT, dist
        )
        try:
            V = m.vcov()
        except RuntimeError:
            refused += 1
            continue
        est.append((pi, ov))
        for i, (v, gr, t) in enumerate(((pi, gp, tpi), (ov, go, tov))):
            d = gr.reshape(2, 7).T.ravel()
            se = np.sqrt(d @ V @ d) / (v * (1 - v))
            hit[i] += abs(logit(v) - logit(min(t, 1 - 1e-12))) <= norm.ppf(0.975) * se
    k, est = len(est), np.array(est)
    print(f"{design:<16} n={n} refused vcov {refused} | PI true {tpi:.4f} mean "
          f"{est[:, 0].mean():.4f} coverage {hit[0] / k:.3f} | OVL true {tov:.4f} mean "
          f"{est[:, 1].mean():.4f} coverage {hit[1] / k:.3f} ({k} fits)")


def size(reps):
    n = 200
    g = np.repeat([0.0, 1.0], n // 2)
    for order in (1, 2, 3, 6):
        rng, lr, ra, bind = np.random.default_rng(2), [], [], 0
        for _ in range(reps):
            y = 0.8 * g + rng.logistic(size=n)
            sup = (y.min() - 0.05, y.max() + 0.05)
            kw = {"base_distribution": "logistic", "optimizer_config": CFG}
            m1 = MLT(order, sup, **kw).fit(y, X=g[:, None])
            ib = InteractionBasis(BernsteinBasis(order, sup), OneHotBasis(2))
            m2 = ConditionalTransformationModel(ib, **kw).fit(y, X=g)
            tb, be = m1.theta_[:-1], m1.theta_[-1]
            bind += bool(np.any(np.diff(tb) < 1e-6))
            lr.append(anova(m1, m2).p_value[1])
            th = np.column_stack([tb, tb + be]).ravel()
            S = score_matrix(th, ib, y, g, base_distribution="logistic").sum(axis=0)
            H = hessian(th, ib, y, g, base_distribution="logistic")
            ra.append(chi2.sf(S @ np.linalg.solve(H, S), order))
        print(f"order {order} df {order}: binding row in {bind}/{reps} shift fits, "
              f"LR {np.mean(np.array(lr) < 0.05):.3f}, Rao {np.mean(np.array(ra) < 0.05):.3f}",
              flush=True)


if sys.argv[1] == "cover":
    cover(sys.argv[2], int(sys.argv[3]))
else:
    size(int(sys.argv[2]))
