# Frozen sparse-support cells under the convex KKT certificate

Corpus record for
[Convex KKT certificate in the test checker](https://github.com/RMKruse/mltpy/issues/226)
(ADR 0009). The 36 frozen sparse-support cells are refitted on the code under
test (trust-constr, the frozen data and starts) by the worker of
[`sparse-support-acceptance/run.py`](../sparse-support-acceptance/run.py), as in
[`rank-aware-certificate/current-head/`](../rank-aware-certificate/current-head/README.md).
Each returned point then goes through `accept` in `tests/_solver_checker.py`,
with the problem definition built independently from the same frozen data.
**This is recorded evidence, not sparse-support acceptance**, which remains with
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210).

Base `3fba2c9` plus the certificate change (the checker's sha256 is in
[`results.json`](results.json)). Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
macOS arm64, one BLAS thread; 59 s of fitting.

| Cells (36) | Strict verdict | Certificate | Count |
|---|---|---|---:|
| Unscaled shift (exact + right) | inconclusive (rank) | certified | 18 |
| Unscaled interaction (exact) | inconclusive (rank) | certified | 4 |
| Unscaled interaction (exact), residual gates pass only at 1e-7 and 1e-6 (5) or only at 1e-6 (6) | inconclusive (rank) | not certified | 11 |
| Unscaled shift, start `perturbed_1_r0.1`, no restarts | none: `RuntimeError`, no finite feasible candidate | none (raising) | 3 |

- **Counts: 22 certified / 11 not certified / 3 raising**, equal to the baseline
  at `0ee83e9`, and equal cell by cell: a cell is certified exactly when the
  baseline passed every residual gate at all three thresholds, and the same three
  starts raise.
- Every strict verdict reproduces the worker's own observed `check`.
- All 33 returned points are in class. The smallest positive-weight observation
  h is 5.9e-4, far from the 1e-8 kink band.
- Certified points have stationarity ≤ 1.9e-9 at every threshold. The 11
  interaction points that are not certified fail stationarity at τ = 1e-8, from
  1.0e-5 to 0.33. ADR 0009 counts a failure at any threshold.

Run from the repository root:

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONWARNINGS=ignore \
  .venv/bin/python research/convex-kkt-certificate/replay.py
```
