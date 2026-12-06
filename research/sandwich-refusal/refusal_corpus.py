"""#253 on the #252 corpus: refusals per mode, and whether the unclipped
confband() variance ever rounds negative (a negative Var(eta) gives a NaN band)."""

import warnings
from collections import Counter

import numpy as np

from mltpy import MLT, OptimizerConfig

warnings.simplefilter("ignore")
outcomes: Counter[tuple[str, str]] = Counter()
probe_hits = 0
band_calls = 0
min_var = np.inf
n_ok = 0
for seed in range(40):
    rng = np.random.default_rng(seed)
    for n in (50, 200):
        for order in (3, 6):
            y = rng.exponential(1.0, n)
            m = MLT(
                order=order,
                base_distribution="exponential",
                support=(0.0, float(y.max())),
                optimizer_config=OptimizerConfig(random_state=0),
            )
            try:
                m.fit(y)
            except Exception:
                outcomes[("fit", "raises")] += 1
                continue
            n_ok += 1
            for r in ("active", "auglag", None):
                try:
                    m.vcov(r)
                    outcomes[(str(r), "returns")] += 1
                except RuntimeError as e:
                    key = "refused" if "negative diagonal" in str(e) else str(e)[:40]
                    outcomes[(str(r), key)] += 1
            for name, call in (
                ("sandwich_se", lambda: m.sandwich_se()),
                ("wald_info", lambda: m.wald_test(np.eye(order + 1))),
                ("wald_sand", lambda: m.wald_test(np.eye(order + 1), vcov="sandwich")),
            ):
                try:
                    call()
                    outcomes[(name, "returns")] += 1
                except Exception as e:
                    outcomes[(name, type(e).__name__ + ": " + str(e)[:50])] += 1
            grid = np.linspace(0.0, float(y.max()), 201)
            V = m._vcov("active")
            for what in ("trafo", "distribution", "survivor", "density", "hazard"):
                g = grid[1:] if what in ("density", "hazard") else grid
                band_calls += 1
                try:
                    band = m.confband(g, what=what)
                    if not np.all(np.isfinite(band)):
                        probe_hits += 1
                        print("NONFINITE BAND", seed, n, order, what)
                except Exception as e:
                    outcomes[("confband " + what, type(e).__name__)] += 1
            # Direct Var(eta) on the trafo scale: J = B(y).
            B = m.basis.evaluate(grid)
            min_var = min(min_var, float(np.einsum("ij,jk,ik->i", B, V, B).min()))
print("fits", n_ok)
for k, v in sorted(outcomes.items()):
    print(k, v)
print("confband calls", band_calls, "non-finite bands", probe_hits)
print("min trafo Var(eta) over all fits and grid points", min_var)
