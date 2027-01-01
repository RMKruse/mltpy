"""The 09 corpus: 25 designs, fixed before any fit was run, and 6 stress designs
(names ``x_*``) added after seed 0 had been seen, to look for mltpy's losses.

    python 09-corpus.py <real-data dir> <outdir> [n_seeds]

Writes one JSON per design and seed: the data, the bases, the base distribution.
Python and R fit exactly this file. Simulated designs get seeds 0 .. n_seeds-1,
real data one entry. Every design keeps to what both packages can fit: no
exponential base (mltpy adds support rows there that mlt lacks), exact responses
on interactions (mltpy 0.6.0 has nothing else).
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from typing import Any  # heterogeneous JSON records

import numpy as np

REAL = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1


def real(name: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(REAL / f"{name}.csv")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def supp(v: np.ndarray, pad: float = 0.02) -> list[float]:
    d = np.ptp(v) * pad
    return [float(v.min() - d), float(v.max() + d)]


def spec(name: str, group: str, dist: str, oy: int, y: np.ndarray, **kw: Any) -> dict[str, Any]:
    s: dict[str, Any] = dict(name=name, group=group, dist=dist, order_y=oy,
                             y=y, y_support=kw.pop("y_support", None) or supp(y),
                             xbasis=None, cens="none")
    s.update(kw)
    return s


def bsbs(name: str, dist: str, oy: int, ox: int, y: np.ndarray, x: np.ndarray,
         **kw: Any) -> dict[str, Any]:
    group = "scaled interaction" if "Z" in kw else "bs x bs"
    return spec(name, group, dist, oy, y, xbasis="bernstein", order_x=ox, x=x,
                x_support=kw.pop("x_support", None) or supp(x, 0.0), **kw)


def ohbs(name: str, dist: str, oy: int, K: int, y: np.ndarray, g: np.ndarray,
         **kw: Any) -> dict[str, Any]:
    group = "scaled interaction" if "Z" in kw else "onehot x bs"
    return spec(name, group, dist, oy, y, xbasis="onehot", K=K, x=g, **kw)


def simulated(seed: int) -> list[dict[str, Any]]:
    out = []

    def rng(k: int) -> np.random.Generator:
        return np.random.default_rng([90, k, seed])

    r = rng(1); x = r.uniform(size=500)
    y = 1 + 2 * x + (0.5 + x) * r.standard_normal(500)
    out.append(bsbs("bsbs_easy", "normal", 6, 3, y, x))

    r = rng(2); x = r.uniform(size=300)
    y = np.sin(3 * x) + np.where(r.uniform(size=300) < 0.5, -1, 1) * (1 + x) + 0.3 * r.standard_normal(300)
    out.append(bsbs("bsbs_bimodal_6x6", "normal", 6, 6, y, x))

    r = rng(3); x = r.uniform(size=400)
    y = np.exp(0.5 * x + 0.6 * r.logistic(size=400))
    out.append(bsbs("bsbs_skew_10x5_logistic", "logistic", 10, 5, y, x))

    r = rng(4); x = r.uniform(size=400)
    y = r.weibull(1.5, 400) * np.exp(x * (1 - x) * 3)
    out.append(bsbs("bsbs_8x8_mev", "min_extreme_value", 8, 8, y, x))

    r = rng(5); u = r.uniform(size=250)
    x = np.where(u < 0.48, u / 0.48 * 0.3, 0.7 + (u - 0.48) / 0.52 * 0.3)
    y = 2 * x + (0.4 + x) * r.standard_normal(250)
    out.append(bsbs("bsbs_xgap_6x6", "normal", 6, 6, y, x, x_support=[0.0, 1.0]))

    r = rng(6); x = r.uniform(size=60)
    y = x + 0.5 * r.standard_normal(60)
    out.append(bsbs("bsbs_small_n60_8x5", "normal", 8, 5, y, x))

    r = rng(7); sizes = [200, 50, 12, 4, 2]
    g = np.repeat(np.arange(5.0), sizes)
    y = 0.3 * g + (1 + 0.2 * g) * r.standard_normal(g.size)
    out.append(ohbs("oh5_sparse_strata", "normal", 6, 5, y, g))

    r = rng(8); g = np.repeat(np.arange(8.0), 8)
    y = 0.2 * g + r.logistic(size=64)
    out.append(ohbs("oh8_n8_each_logistic", "logistic", 6, 8, y, g))

    r = rng(9); g = r.integers(0, 4, 300).astype(float)
    y = np.round(2 * (g + r.gamma(2.0, 1.0, 300))) / 2
    out.append(ohbs("oh4_ties_order10", "normal", 10, 4, y, g))

    r = rng(10); g = r.integers(0, 3, 300).astype(float)
    y = 0.5 * g + r.laplace(size=300)
    out.append(ohbs("oh3_laplace", "laplace", 5, 3, y, g))

    r = rng(11); g = r.integers(0, 3, 400).astype(float); z = r.standard_normal(400)
    y = 0.7 * g + np.exp(-0.4 * z) * r.standard_normal(400)
    out.append(ohbs("sc_oh3_normal", "normal", 6, 3, y, g, Z=z[:, None]))

    r = rng(12); x = r.uniform(size=400); z = r.standard_normal(400)
    y = 1 + 2 * x + np.exp(0.3 * z) * (0.5 + x) * r.standard_normal(400)
    out.append(bsbs("sc_bsbs_6x3_normal", "normal", 6, 3, y, x, Z=z[:, None]))

    r = rng(13); x = r.uniform(size=300); Z = r.standard_normal((300, 2))
    y = np.exp(0.4 * x + 0.5 * np.exp(0.3 * Z[:, 0]) * r.logistic(size=300))
    out.append(bsbs("sc_bsbs_8x4_logistic_2z", "logistic", 8, 4, y, x, Z=Z))

    r = rng(14); g = np.repeat(np.arange(4.0), [120, 25, 6, 3]); z = r.standard_normal(g.size)
    y = 0.4 * g + np.exp(0.3 * z) * r.standard_normal(g.size)
    out.append(ohbs("sc_oh4_sparse", "normal", 6, 4, y, g, Z=z[:, None]))

    r = rng(15); X = r.standard_normal((100, 2))
    y = np.where(r.uniform(size=100) < 0.5, -2, 2) + X @ [0.5, -0.3] + 0.4 * r.standard_normal(100)
    out.append(spec("sh_order15_n100", "shift", "normal", 15, y, X=X))

    r = rng(16); X = r.standard_normal((300, 2))
    t = 5 + X @ [0.8, -0.5] + r.logistic(size=300); wd = r.uniform(0.3, 1.5, 300); u = r.uniform(size=300)
    lo, hi = t - u * wd, t + (1 - u) * wd
    out.append(spec("sh_interval_logistic", "shift", "logistic", 6, lo, y_upper=hi,
                    y_support=supp(np.r_[lo, hi]), X=X, cens="interval"))

    r = rng(17); x = r.standard_normal((300, 1))
    y = 1 + 0.6 * x[:, 0] + np.exp(0.3 * x[:, 0]) * r.standard_normal(300)
    out.append(spec("sh_scaled_normal", "scaled shift", "normal", 6, y, X=x, Z=x))

    r = rng(18); X = r.standard_normal((400, 1))
    t = r.weibull(1.3, 1500) * 3; e = r.uniform(0, 2, 1500); keep = np.flatnonzero(t > e)[:400]
    t, e = t[keep] * np.exp(-0.3 * X[: keep.size, 0]), e[keep]
    ok = t > e; t, e, X = t[ok], e[ok], X[: keep.size][ok]
    c = e + r.exponential(4.0, t.size)
    out.append(spec("sh_lefttrunc_mev", "shift", "min_extreme_value", 6, np.minimum(t, c),
                    y_support=[0.0, float(np.minimum(t, c).max() * 1.02)], trunc_lower=e,
                    event=(t <= c).astype(float), X=X, cens="right"))
    return out


def stress(seed: int) -> list[dict[str, Any]]:
    out = []

    def rng(k: int) -> np.random.Generator:
        return np.random.default_rng([91, k, seed])

    r = rng(1); x = r.uniform(size=300)
    y = 2 * x + (0.5 + x) * np.clip(r.standard_cauchy(300), -15, 15)
    out.append(bsbs("x_cauchy_6x3", "cauchy", 6, 3, y, x))

    r = rng(2); x = r.uniform(size=300)
    y = 2 * x + (0.5 + x) * r.laplace(size=300)
    out.append(bsbs("x_laplace_6x4", "laplace", 6, 4, y, x))

    r = rng(3); x = r.uniform(size=60); Z = r.standard_normal((60, 2))
    y = x + np.exp(0.6 * Z[:, 0]) * r.standard_normal(60)
    out.append(bsbs("x_sc_n60_6x3_2z", "normal", 6, 3, y, x, Z=Z))

    r = rng(4); g = r.integers(0, 6, 240).astype(float); z = r.standard_normal(240)
    y = 0.5 * g + np.exp(0.5 * z) * r.logistic(size=240)
    out.append(ohbs("x_sc_oh6_order10", "logistic", 10, 6, y, g, Z=z[:, None]))

    r = rng(5); X = r.standard_normal((3000, 1))
    t = r.weibull(1.5, 3000) * 2 * np.exp(-0.3 * X[:, 0]); e = r.uniform(0, 4, 3000)
    k = np.flatnonzero(t > e)[:120]
    out.append(spec("x_trunc_heavy_order8", "shift", "min_extreme_value", 8, t[k],
                    y_support=[0.0, float(t[k].max() * 1.02)], trunc_lower=e[k],
                    event=np.ones(k.size), X=X[k], cens="right"))
    if seed == 0:
        r = rng(6); x = r.uniform(size=20000)
        y = 1 + 2 * x + (0.5 + x) * r.gumbel(size=20000)
        out.append(bsbs("x_n20000_6x4", "normal", 6, 4, y, x))
    return out


def fixed() -> list[dict[str, Any]]:
    f, b, c, i, a, s = (real(k) for k in ("faithful", "boston", "chick", "iris", "airquality", "gbsg2"))
    std = lambda v: (v - v.mean()) / v.std(ddof=1)  # noqa: E731
    return [
        bsbs("faithful_8x4", "normal", 8, 4, f["y"], f["x"]),
        bsbs("boston_lstat_6x4", "normal", 6, 4, b["medv"], b["lstat"]),
        bsbs("chick_6x3", "normal", 6, 3, c["y"], c["x"]),
        ohbs("iris_oh3", "normal", 6, 3, i["y"], i["g"]),
        bsbs("sc_airquality_6x3", "normal", 6, 3, a["y"], a["x"], Z=a["z"][:, None]),
        spec("boston_shift", "shift", "normal", 6, b["medv"],
             X=np.column_stack([std(b[k]) for k in ("lstat", "rm", "crim", "nox", "age", "dis")])),
        spec("gbsg2_cox", "shift", "min_extreme_value", 6, s["time"],
             y_support=[0.0, float(s["time"].max() * 1.02)], event=s["cens"], cens="right",
             X=np.column_stack([s[k] for k in ("horTh", "age", "tsize", "pnodes")])),
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(s, 0) for s in fixed()]
    for seed in range(N_SEEDS):
        todo += [(s, seed) for s in simulated(seed) + stress(seed)]
    for s, seed in todo:
        s["seed"] = seed
        s["n"] = len(s["y"])
        rec = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        (OUT / f"{s['name']}__{seed}.json").write_text(json.dumps(rec))
    print(len(todo), "design files")


if __name__ == "__main__":
    main()
