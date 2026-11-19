# Frozen sparse-support cells, refitted at `0ee83e9`

Evidence for
[Should a validated rank-aware certificate supplement sparse-support acceptance?](https://github.com/RMKruse/mltpy/issues/215)
and ADR 0009. The [parent report](../REPORT.md) inspected the saved points from
`106cb8c`; this replay refits the same 36 cells on current code (trust-constr,
the same frozen data and starts) and records the unchanged strict checker's
complete per-threshold evidence. **Nothing is certified here, and no production
code, checker, threshold or test changed.**

Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS arm64, one BLAS thread. The
source hashes are in [`results.json`](results.json).

| Cells (36) | Residual gates pass at 1e-8 / 1e-7 / 1e-6 | Strict verdict | Count |
|---|---|---|---:|
| Unscaled shift (exact + right) | all three; 10,001 active rows, rank 3; stationarity ≤ 1.2e-12 | inconclusive (rank) | 18 |
| Unscaled shift, start `perturbed_1_r0.1`, no restarts | none: `RuntimeError`, no finite feasible candidate (primal violation > 1e-8) | none | 3 |
| Unscaled interaction (exact) | all three; about 10,006 active rows, rank 8–9 | inconclusive (rank) | 4 |
| Unscaled interaction (exact) | only at 1e-7 and 1e-6 (5) or only at 1e-6 (6); stationarity at 1e-8 from 1.0e-5 to 0.33 | inconclusive (rank) | 11 |

All 36 are in the convex class of ADR 0009. Once validated, the convex KKT
certificate would certify the 22 points that pass at every threshold and
nothing else. In the frozen run, the three raising starts returned feasible
points; that change belongs to
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210).

Run from the repository root (about two minutes):

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONWARNINGS=ignore \
  .venv/bin/python research/rank-aware-certificate/current-head/replay.py
```
