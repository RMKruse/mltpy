"""Write four designs for the R parity check of the data-driven start (#234).

Usage: ``python research/truncated-search-default/parity_designs.py <out.csv>``

Normal with covariates, weights (one zero), offsets and ties; logistic, plain;
exponential with covariates; minimum extreme value with heavy ties, weights and
covariates. Truncation does not enter the start (R's ``pstart`` ignores it).
"""

import csv
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(1)
n = 200
x1, x2 = rng.normal(size=n), rng.normal(size=n)
designs = {
    "d1_normal_X_w_off_ties": dict(
        y=np.round(1 + x1 + rng.normal(size=n), 1), X=True, w=True, off=True
    ),
    "d2_logistic_plain": dict(y=rng.logistic(size=n) + 3, X=False, w=False, off=False),
    "d3_exponential_X": dict(
        y=rng.exponential(size=n) * np.exp(0.3 * x1), X=True, w=False, off=False
    ),
    "d4_minev_heavyties_w": dict(
        y=rng.integers(0, 10, size=n).astype(float) + 0.5, X=True, w=True, off=False
    ),
}
w = rng.uniform(0.2, 2.0, size=n)
w[3] = 0.0
off = rng.normal(scale=0.3, size=n)
with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["design", "y", "x1", "x2", "w", "off"])
    for name, d in designs.items():
        for i in range(n):
            wr.writerow(
                [
                    name,
                    repr(float(d["y"][i])),
                    repr(float(x1[i])),
                    repr(float(x2[i])),
                    repr(float(w[i] if d["w"] else 1.0)),
                    repr(float(off[i] if d["off"] else 0.0)),
                ]
            )
