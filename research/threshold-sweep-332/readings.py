"""Do the two readings of MFCQ qualify the same points? (#332)

``verify`` reads MFCQ at every threshold once LICQ fails at one (ADR 0015,
Decision 3), ``verify_kink`` only where LICQ fails (ADR 0017, Decision 4). The
active sets are nested in τ and t* cannot rise as rows join, so the readings
should qualify the same points. This draws small problems with dependent rows
whose slacks fall in different threshold bands and compares the qualification of
the two certificates, the kink one with no kink candidate.

Usage: ``PYTHONPATH=src python research/threshold-sweep-332/readings.py``
"""

from __future__ import annotations

from collections import Counter

import numpy as np

import mltpy._convergence as gate
from mltpy.constraints import ConstraintMatrices

DRAWS = 5_000
# Normalised slacks: active from 1e-8, 1e-7 or 1e-6 on, or never.
SLACKS = np.array([0.0, 5e-8, 5e-7, 1e-3])


def main() -> None:
    rng = np.random.default_rng(332)
    seen: Counter[tuple[str | None, str | None, int]] = Counter()
    for _ in range(DRAWS):
        n = int(rng.integers(1, 5))
        m = int(rng.integers(1, 7))
        A = rng.integers(-2, 3, (m, n)).astype(np.float64)
        if m > 1 and rng.random() < 0.5:  # near-opposing rows: small margins
            A[1] = -A[0] + rng.choice([0.0, 1e-4, 1e-2]) * rng.normal(size=n)
        q = int(rng.integers(0, 2)) if n > 1 else 0
        C = rng.integers(-1, 2, (q, n)).astype(np.float64)
        theta = rng.normal(size=n)
        slack = rng.choice(SLACKS, m)
        b = A @ theta - slack * np.maximum(1.0, np.abs(A).sum(axis=1))
        cm = ConstraintMatrices(A, b, C, C @ theta)
        gradient = A.T @ rng.random(m) * (slack == 0).any()
        empty = np.zeros(0)
        point = gate.KinkPoint(
            h=empty,
            terms=np.zeros((0, n)),
            movable=empty.astype(np.bool_),
            unresolved=empty.astype(np.bool_),
            rows=empty.astype(np.intp),
        )
        smooth = gate.verify(theta, 0.0, gradient, cm, theta)
        kink = gate.verify_kink(theta, gradient, point, cm, theta)
        read = sum("t_star" in r for r in kink.get("per_threshold", {}).values())
        seen[
            (
                smooth.get("constraint_qualification"),
                kink.get("constraint_qualification"),
                read,
            )
        ] += 1
    print(f"{DRAWS} draws; (smooth, kink, thresholds where kink read MFCQ): count")
    for key, count in sorted(seen.items(), key=str):
        print(f"  {key}: {count}")
    print("disagreements:", sum(n for (a, b, _), n in seen.items() if a != b))


if __name__ == "__main__":
    main()
