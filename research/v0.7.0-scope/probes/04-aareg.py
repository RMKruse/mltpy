"""Probe 04-aareg (mltpy side): how much of tram::Aareg does mltpy reach today?

Usage: .venv/bin/python -I 04-aareg.py <outdir of 04-aareg.R> <repo>/src
Only public mltpy names; the last block is a scratch optimiser, not library code.
"""

import sys
import time
import warnings

sys.path.insert(0, sys.argv[2])
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from mltpy import (
    BernsteinBasis,
    CensoredData,
    CensoringType,
    InteractionBasis,
    OneHotBasis,
    OptimizerConfig,
)
from mltpy import ConditionalTransformationModel as CTM

OUT = sys.argv[1]
warnings.simplefilter("always")


def rd(name):
    return np.genfromtxt(f"{OUT}/{name}.csv", delimiter=",", names=True, dtype=None,
                         encoding="utf-8")


def r_ref(name):
    d = rd(name)
    return float(d["ll"][0]), float(d["b"][0]), d["cf"].reshape(-1, 7).T


def right(t, ev):
    return CensoredData(exact=np.where(ev, t, np.nan), lower=t.copy(),
                        upper=np.where(ev, t, np.inf))


def report(tag, ll, r):
    print(f"{tag:<52s} mltpy {ll:.8f}  R {r:.8f}  diff {ll - r:+.2e}")


CFG = OptimizerConfig(random_state=0)
g, e = rd("gbsg2"), rd("exact")
t, ev, tr, age = g["time"].astype(float), g["cens"] == 1, g["horTh"], g["age"] * 1.0

print("A. exact data, InteractionBasis, exponential base, no pin on Theta[0, :]")
ll_r, b, cf = r_ref("aareg_exact_horTh")
m = CTM(InteractionBasis(BernsteinBasis(6, (0.0, b)), OneHotBasis(2)),
        base_distribution="exponential", optimizer_config=CFG)
t0 = time.perf_counter()
m.fit(e["time"].astype(float), e["horTh"].astype(float))
report("  y | horTh, OneHotBasis(2)", m.result_.log_likelihood, ll_r)
R = np.column_stack([cf[:, 0], cf.sum(axis=1)])
print("   converged", m.result_.converged, " max|Theta - R|",
      f"{np.abs(m.Theta_ - R).max():.1e}", " Theta[0]", m.Theta_[0],
      " n_free", m.n_free_params_, "(R df 12)", f"{time.perf_counter() - t0:.1f}s")
ll_r, b, cf = r_ref("aareg_exact_age")
lo, hi = float(e["age"].min()), float(e["age"].max())
m = CTM(InteractionBasis(BernsteinBasis(6, (0.0, b)), BernsteinBasis(1, (lo, hi))),
        base_distribution="exponential", optimizer_config=CFG)
t0 = time.perf_counter()
m.fit(e["time"].astype(float), e["age"].astype(float))
report("  y | age, BernsteinBasis(1, range(age))", m.result_.log_likelihood, ll_r)
R = np.column_stack([cf[:, 0] + lo * cf[:, 1], cf[:, 0] + hi * cf[:, 1]])
print("   converged", m.result_.converged, " max|Theta - R|",
      f"{np.abs(m.Theta_ - R).max():.1e}", " Theta[0]", m.Theta_[0],
      f"{time.perf_counter() - t0:.1f}s")

print("B. what refuses")
ib = InteractionBasis(BernsteinBasis(6, (0.0, 3000.0)), OneHotBasis(2))
for tag, kw, y, cens in [
    ("right-censored rows", {}, right(t, ev), CensoringType.RIGHT),
    ("fixed_params={0: 0.0}", {"fixed_params": {0: 0.0}}, t[ev], CensoringType.NONE),
]:
    try:
        CTM(ib, base_distribution="exponential", censoring=cens,
            optimizer_config=OptimizerConfig(random_state=0, **kw)).fit(
                y, (tr if y is not t[ev] and cens is not CensoringType.NONE
                    else tr[ev]).astype(float))
        print("  ", tag, "-> fitted")
    except Exception as exc:
        print("  ", tag, "->", type(exc).__name__, str(exc)[:110])
try:
    CTM(BernsteinBasis(6, (0.0, 1500.0)), censoring=CensoringType.RIGHT,
        base_distribution="exponential").fit(right(t, ev))
except Exception as exc:
    print("   times beyond support 1500 ->", type(exc).__name__, str(exc)[:110])

print("C. right-censored, a factor: one shift fit per level (theta_0 = 0 pinned)")
ll_r, b, cf = r_ref("aareg_full_horTh")
tot, th = 0.0, []
for k in (0, 1):
    i = tr == k
    f = CTM(BernsteinBasis(6, (0.0, b)), censoring=CensoringType.RIGHT,
            base_distribution="exponential",
            optimizer_config=OptimizerConfig(random_state=0, lower=0.0)
            ).fit(right(t[i], ev[i]))
    tot += f.result_.log_likelihood
    th.append(f.theta_)
    print("   level", k, "converged", f.result_.converged, "n_free", f.n_free_params_)
report("  sum of two fits", tot, ll_r)
R = np.column_stack([cf[:, 0], cf.sum(axis=1)])
print("   max|theta - R|", f"{np.abs(np.column_stack(th) - R).max():.1e}")

print("D. scratch: right-censored Aalen model with general inequality rows (V x D)")


def aalen(Bx, V, b):
    a = BernsteinBasis(6, (0.0, b))
    A, dA = a.evaluate_with_derivative(t)
    H = (A[:, :, None] * Bx[:, None, :]).reshape(t.size, -1)
    dH = (dA[:, :, None] * Bx[:, None, :]).reshape(t.size, -1) * b
    D = np.diff(np.eye(7), axis=0)
    G = np.kron(D, V)                       # one block of rows per vertex of x
    q = Bx.shape[1]
    free = np.arange(q, 7 * q)              # Theta[0, :] = 0
    H, dH, G = H[:, free], dH[:, free], G[:, free]
    w = H.sum(axis=0)
    n = t.size

    def fg(th):
        d = dH[ev] @ th
        if d.min() <= 0:
            return np.inf, np.zeros_like(th)
        return (w @ th - np.log(d).sum()) / n, (w - dH[ev].T @ (1 / d)) / n

    def hess(th):
        d = dH[ev] @ th
        return (dH[ev] / d[:, None] ** 2).T @ dH[ev] / n

    th0 = np.kron(np.arange(1, 7) / 6.0, np.r_[1.0, np.zeros(q - 1)])
    r = minimize(fg, th0, jac=True, hess=hess, method="trust-constr",
                 constraints=[LinearConstraint(G, 0.0, np.inf)],
                 options=dict(gtol=1e-10, xtol=1e-13, maxiter=5000,
                              initial_barrier_parameter=1e-6))
    ll = -r.fun * n - ev.sum() * np.log(b)
    return ll, (G @ r.x).min(), G.shape


u = (age - age.min()) / (age.max() - age.min())
one = np.ones_like(u)
for tag, Bx, V in [
    ("y | horTh", np.column_stack([one, tr]), [[1, 0], [1, 1]]),
    ("y | age", np.column_stack([one, u]), [[1, 0], [1, 1]]),
    ("y | horTh + age", np.column_stack([one, tr, u]),
     [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]]),
]:
    ref = {"y | horTh": "aareg_full_horTh", "y | age": "aareg_full_age"}.get(
        tag, "aareg_full_two")
    ll_r, b, _ = r_ref(ref)
    ll, slack, shape = aalen(Bx, np.array(V, float), b)
    report(f"  {tag}, rows x params {shape}", ll, ll_r)
    print("   min slack", f"{slack:.1e}")
