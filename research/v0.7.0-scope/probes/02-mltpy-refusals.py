"""What mltpy refuses today on InteractionBasis, one call per restriction.

Run: as 02-prototype-parity.py (no argument).
"""

import warnings

import numpy as np

from mltpy import (
    BernsteinBasis, CensoredData, CensoringType, Coxph, InteractionBasis,
    LegendreBasis, OneHotBasis, OptimizerConfig, OrdinalBasis, Polr,
    PolynomialBasis,
)
from mltpy import ConditionalTransformationModel as CTM

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
n = 120
s = rng.integers(0, 3, n).astype(float)
y = np.clip(4 + s + rng.normal(size=n), 0.1, 9.9)
z = rng.uniform(size=(n, 1))
sup = (0.0, 10.0)
ev = rng.uniform(size=n) < 0.6
nan = np.full(n, np.nan)
right = CensoredData(np.where(ev, y, nan), y, np.where(ev, y, np.inf))
left = CensoredData(np.where(ev, y, nan), np.where(ev, y, -np.inf), y)
itv = CensoredData(nan, np.floor(y), np.ceil(y))
lev = rng.integers(1, 4, n)
ordinal = CensoredData(nan, np.where(lev > 1, lev - 1.0, -np.inf),
                       np.where(lev < 3, lev * 1.0, np.inf))
trunc = CensoredData(y, y, y, trunc_lower=0.5 * y)
cfg = OptimizerConfig(random_state=0)
C = CensoringType


def ib(yb=None, xb=None):
    return InteractionBasis(yb or BernsteinBasis(4, sup), xb or OneHotBasis(3))


def fit(data=y, base="normal", basis=None, x=s, scaling=None, **kw):
    cens = kw.pop("censoring", C.NONE)
    m = CTM(basis or ib(), base_distribution=base, censoring=cens, scaling=scaling,
            optimizer_config=OptimizerConfig(random_state=0, **kw))
    return m.fit(data, X=x)


CASES = {
    "exact (works)": lambda: fit(),
    "exact + scaling (works)": lambda: fit(scaling=z),
    "right": lambda: fit(right, censoring=C.RIGHT),
    "left": lambda: fit(left, censoring=C.LEFT),
    "interval": lambda: fit(itv, censoring=C.INTERVAL),
    "truncated": lambda: fit(trunc),
    "fixed_params": lambda: fit(fixed_params={0: -3.0}),
    "lower": lambda: fit(lower=-3.0),
    "upper": lambda: fit(upper=3.0),
    "profile confint": lambda: fit().confint(parm=[0], type="profile"),
    "exponential (works)": lambda: fit(base="exponential"),
    "exponential + scaling": lambda: fit(base="exponential", scaling=z),
    "y | s ~ x (two columns)": lambda: fit(x=np.column_stack([s, z])),
    "Coxph(interacting) right": lambda: Coxph(
        order=4, support=sup, interacting=OneHotBasis(3), optimizer_config=cfg).fit(right, X=s),
    "Polr has interacting=": lambda: Polr(levels=[0, 1, 2], interacting=OneHotBasis(3)),
    "ordinal response basis": lambda: fit(ordinal, basis=ib(OrdinalBasis(3)),
                                          censoring=C.INTERVAL),
    "x-basis Polynomial": lambda: ib(xb=PolynomialBasis(2, sup)),
    "x-basis Legendre": lambda: ib(xb=LegendreBasis(2, sup)),
}
for name, call in CASES.items():
    try:
        r = call()
        ll = getattr(getattr(r, "result_", None), "log_likelihood", None)
        print(f"{name:26s} OK {'' if ll is None else f'logLik {ll:.6f}'}")
    except Exception as e:  # noqa: BLE001 - the probe prints every refusal
        print(f"{name:26s} {type(e).__name__}: {str(e)[:150]}")
