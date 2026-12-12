"""Exact-data gradients, scaled and unscaled, shift and interaction (#221).

Usage: PYTHONPATH=<src> python corpus.py OUT.npz

Every case evaluates ``negative_log_likelihood(..., gradient=True)`` on exact
data, so it runs ``_ll_and_grad_none`` or ``_ll_and_grad_interaction_none``.
``compare.py`` asserts the unscaled arrays are bitwise equal and reports the
largest relative change of the scaled ones.
"""

from __future__ import annotations

import itertools
import sys
import warnings
import zlib

import numpy as np

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import negative_log_likelihood

LINKS = ("normal", "logistic", "min_extreme_value", "max_extreme_value", "laplace")


def _cases() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for link, n, weighted, offset, q_s in itertools.product(
        LINKS, (1, 40, 2000), (False, True), (False, True), (0, 1, 2)
    ):
        tag = f"{link}-n{n}-w{int(weighted)}-o{int(offset)}-q{q_s}"
        rng = np.random.default_rng(zlib.crc32(tag.encode()))
        y = rng.uniform(0.02, 0.98, n)
        X = rng.uniform(0.0, 1.0, (n, 2))
        w = rng.uniform(0.2, 3.0, n) if weighted else None
        if w is not None and n > 1:
            w[::7] = 0.0
        off = rng.normal(0.0, 0.5, n) if offset else None
        Xs = rng.normal(0.0, 0.7, (n, q_s)) if q_s else None
        gamma = rng.normal(0.0, 0.5, q_s)
        base = np.cumsum(np.r_[-2.0, rng.uniform(0.3, 1.5, 6)])

        shift = BernsteinBasis(6, (0.0, 1.0))
        theta = np.r_[base, rng.normal(0.0, 0.5, 2), gamma]
        v, g = negative_log_likelihood(
            theta,
            shift,
            y,
            X=X,
            weights=w,
            offset=off,
            scaling=Xs,
            base_distribution=link,
            gradient=True,
        )
        out[f"shift-{tag}-value"] = np.asarray(v)
        out[f"shift-{tag}-grad"] = g

        inter = InteractionBasis(
            BernsteinBasis(6, (0.0, 1.0)), BernsteinBasis(3, (0.0, 1.0))
        )
        Theta = np.column_stack([base + rng.normal(0.0, 0.1) for _ in range(4)])
        theta_i = np.r_[Theta.ravel(), gamma]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            v, g = negative_log_likelihood(
                theta_i,
                inter,
                y,
                X=X[:, :1],
                weights=w,
                offset=off,
                scaling=Xs,
                base_distribution=link,
                gradient=True,
            )
        out[f"inter-{tag}-value"] = np.asarray(v)
        out[f"inter-{tag}-grad"] = g
    return out


if __name__ == "__main__":
    np.savez(sys.argv[1], **_cases())
