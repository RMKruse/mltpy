import warnings
import numpy as np
from mltpy import MLT, OptimizerConfig
warnings.simplefilter("ignore")
neg = {"active": 0, "auglag": 0, None: 0}; mins = {"active": [], "auglag": [], None: []}; n_ok = 0
for seed in range(40):
    rng = np.random.default_rng(seed)
    for n in (50, 200):
        for order in (3, 6):
            y = rng.exponential(1.0, n)
            m = MLT(order=order, base_distribution="exponential", support=(0.0, float(y.max())),
                    optimizer_config=OptimizerConfig(random_state=0))
            try:
                m.fit(y)
            except Exception as e:
                continue
            n_ok += 1
            for r in neg:
                try:
                    d = np.diag(m._vcov(r))
                except Exception:
                    continue
                mins[r].append(d.min())
                if np.any(d < 0):
                    neg[r] += 1
print("fits", n_ok, "negative-diag counts", neg)
for r, v in mins.items():
    v = np.array(v); print(r, "min diag over fits: smallest", v.min() if v.size else None, "n<0", int((v<0).sum()))
