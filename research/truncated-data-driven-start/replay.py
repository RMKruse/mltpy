"""Fits that keep the linear start replay bit for bit (#239).

Usage (from the repo root, once per tree):

    PYTHONPATH=<tree>/src python research/truncated-data-driven-start/replay.py out.json
    python research/truncated-data-driven-start/replay.py --compare a.json b.json

Each design is fitted with every solver at a fixed seed. Every float of
θ, the log-likelihood, the search records and the counters is written as
``float.hex``, so ``--compare`` reports any bit that moved. The designs are
the fits ADR 0013 leaves on the linear start: untruncated (exact, censored,
weighted, pinned, exponential with offsets, scaled, interaction), truncated
with a censored positive-weight row (the R ``ll_trunc_*`` fixture and a
synthetic interval-censored design), and truncation only on zero-weight rows.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parents[2] / "reference"


def hexes(values):
    return [float(v).hex() for v in np.ravel(np.asarray(values, dtype=float))]


def designs():
    from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
    from mltpy.variables import CensoredData, CensoringType

    rng = np.random.default_rng(2390)
    n = 60
    X = rng.normal(size=(n, 2))
    y = np.clip(0.5 + 0.1 * X[:, 0] + 0.15 * rng.normal(size=n), 0.03, 0.97)
    t = rng.exponential(np.exp(0.3 * X[:, 0]))
    w = rng.uniform(0.5, 2.0, n)
    off = rng.uniform(-0.2, 0.3, n)
    b = BernsteinBasis(order=5, support=(0.0, 1.0))
    bt = BernsteinBasis(order=4, support=(0.0, float(t.max()) + 0.1))
    ll_y, ll_event, ll_lower = (
        np.loadtxt(REF / f"{k}.txt") for k in ("ll_trunc_y", "ll_trunc_event", "ll_trunc_lower")
    )
    zero_w_trunc = CensoredData(
        exact=y.copy(), lower=y.copy(), upper=y.copy(),
        trunc_lower=np.where(np.arange(n) == 0, 0.01, -np.inf),
    )
    w0 = np.ones(n)
    w0[0] = 0.0
    left, right = y - 0.05, y + 0.05
    interval = np.isin(np.arange(n), np.arange(0, n, 4))
    ic_trunc = CensoredData(
        exact=np.where(interval, np.nan, y),
        lower=np.where(interval, left, y),
        upper=np.where(interval, right, y),
        trunc_lower=np.full(n, 0.01),
        trunc_upper=np.full(n, 0.99),
    )
    return {
        "plain": dict(basis=b, y=y),
        "weighted_offset_covariates": dict(basis=b, y=y, X=X, weights=w, offset=off),
        "pinned": (dict(basis=b, y=y, X=X), dict(lower=-3.0, fixed_params={2: 0.0})),
        "right_censored": dict(
            basis=b, y=CensoredData.right_censored(y, y > 0.7),
            censoring=CensoringType.RIGHT,
        ),
        "exponential_offset": dict(
            basis=bt, y=t, X=X[:, :1], offset=np.abs(off), base_distribution="exponential"
        ),
        "scaled": dict(basis=b, y=y, X=X[:, :1], scaling=X[:, 1:]),
        "interaction": dict(
            basis=InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2)),
            y=y, X=(np.arange(n) % 2).astype(float)[:, None],
        ),
        "r_ll_trunc_right_censored": dict(
            basis=BernsteinBasis(order=4, support=(0.0, 1.0)),
            y=CensoredData.left_truncated(ll_y, ll_lower, censored=ll_event == 0),
            censoring=CensoringType.RIGHT,
        ),
        "interval_censored_truncated": dict(
            basis=b, y=ic_trunc, censoring=CensoringType.INTERVAL
        ),
        "truncation_on_zero_weight_row": dict(basis=b, y=zero_w_trunc, weights=w0),
    }


def run(out):
    from mltpy.optimizer import OptimizerConfig, optimize

    records = {}
    for name, spec in designs().items():
        kwargs, extra = spec if isinstance(spec, tuple) else (spec, {})
        for solver in ("auglag", "slsqp", "trust-constr"):
            config = OptimizerConfig(solver=solver, random_state=7, **extra)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = optimize(config=config, **kwargs)
            except Exception as exc:  # recorded, not hidden
                records[f"{name}/{solver}"] = dict(error=repr(exc)[:200])
                continue
            s = r.search
            records[f"{name}/{solver}"] = dict(
                theta=hexes(r.theta),
                log_likelihood=hexes([r.log_likelihood]),
                converged=bool(r.converged),
                n_iter=int(r.n_iter),
                n_restarts=int(r.n_restarts),
                radii=hexes(s.radii),
                statuses=list(s.statuses),
                objectives=hexes(s.objectives),
                starts=[None if st is None else hexes(st) for st in s.starts],
            )
    Path(out).write_text(json.dumps(records, indent=1))
    print(len(records), "fits")


def compare(a, b):
    A, B = (json.loads(Path(p).read_text()) for p in (a, b))
    moved = [k for k in A if A[k] != B.get(k)]
    print(f"{len(A)} fits, {len(moved)} differ")
    for k in moved:
        print("  ", k)
    return not moved and A.keys() == B.keys()


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    run(sys.argv[1])
