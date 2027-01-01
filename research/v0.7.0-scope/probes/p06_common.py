"""Shared DGP and model builders for the lit-competing probes."""
import sys, time, warnings
sys.path.insert(0, "/Users/entropy/Git/mltpy/src")
import numpy as np
from scipy import stats
from mltpy import (BernsteinBasis, InteractionBasis, OneHotBasis,
                   ConditionalTransformationModel as CTM)
warnings.filterwarnings("ignore")
SUP = (-7.0, 13.0)

def dgp(n, rng):
    """y | x ~ N(1 + x, exp(-0.7 + 1.8 x)): in the interacting class, not in the shift one."""
    x = rng.uniform(size=n)
    return x, 1 + x + np.exp(-0.7 + 1.8 * x) * rng.normal(size=n)

def fit(kind, y, x, order=5, qx=2):
    if kind == "marginal":
        return CTM(BernsteinBasis(order, SUP)).fit(y)
    if kind == "shift":
        return CTM(BernsteinBasis(order, SUP)).fit(y, x[:, None])
    return CTM(InteractionBasis(BernsteinBasis(order, SUP), BernsteinBasis(qx, (0.0, 1.0)))).fit(y, x)

def xarg(kind, x):
    return None if kind == "marginal" else (x[:, None] if kind == "shift" else x)
