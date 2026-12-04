# trust-constr from today's start: the #189 matrix re-run before #211

Evidence for [Widened trust-constr start for shift-path exponential support rows](https://github.com/RMKruse/mltpy/issues/211), part of [Optimizer correctness remediation: implementation umbrella](https://github.com/RMKruse/mltpy/issues/176). No production code was changed.

## Question

#211 would widen trust-constr's start on fits with shift-path exponential support rows. Its justification is [#189](https://github.com/RMKruse/mltpy/issues/189): from the package start, which puts every support row on its bound, trust-constr was rejected on all 12 all-active cases of a 21-case matrix. Since then, the fixed initial barrier of 1e-6 and the in-attempt active-set polish (ADR 0012, #238) have landed. The MFCQ certificate (ADR 0011) can now accept the degenerate vertex these fits end on. Does the stall still happen with today's start?

## Answer

No, on all the evidence here. trust-constr at production defaults, from today's start, returns a point the test checker's `accept` accepts in every case:

| Set | trust-constr fits | accepted | rejected | worst gap to the best accepted mean NLL |
|---|---:|---:|---:|---:|
| #189 matrix, R0 and R3 | 42 | 42 | 0 | 3.4e-9 |
| #211's pre-registered out-of-matrix set | 432 | 432 | 0 | 1.0e-14 |

- **#189 matrix** ([summary.md](summary.md), [results.json](results.json)):
  - Same 21 designs, bit-identical draws, order 6.
  - Fits: trust-constr with `max_restarts` 0 and 3, and auglag R0 as comparator.
  - The 12 cases #189 rejected, zero offset at n = 1,000, 2,000 and 10,000 and constant negative offset, are now MFCQ-certified (strict verdict `inconclusive` on rank only).
  - Every point is within 3.4e-9 mean NLL of the best accepted point of its case, counting #189's own accepted points.
  - At n = 10,000, trust-constr takes 3.6 s (R0) and 11.9 s (R3), at most 196 MiB.
- **Out-of-matrix set** ([out_of_matrix_results.json](out_of_matrix_results.json)): #211's pre-registered grid.
  - Orders 3, 10 and 20.
  - Shift dimensions 1 and 5.
  - 1 and 2 scale columns (scaled rows), or none (linear rows).
  - n = 100 and 1,000.
  - Zero and constant −0.5 offsets, both of which start every support row on its bound.
  - Exact data (exact Hessian) and interval data ±10% (BFGS route).
  - Seeds 0–2; 432 designs.
  - trust-constr and auglag at production defaults.
  - All 432 trust-constr fits are accepted, at most 13.1 s and 124 MiB each, and no fit reports `converged=True` on an unaccepted point.

**Not fixed: what the library reports.** On 18 of the 21 matrix cases and on every out-of-matrix design, the library reports `converged=False` for these accepted points. auglag does the same. The library gate calls each all-active vertex `inconclusive` on rank. That is [Library gate verifies rank-deficient fits under MFCQ](https://github.com/RMKruse/mltpy/issues/247) (ADR 0015), not a start problem.

**New finding (auglag, not trust-constr).** auglag misses on 24 of the 432 out-of-matrix designs, all interval data:

| Rows | Order | Unaccepted fits |
|---|---:|---:|
| linear | 20 | 12 |
| linear | 10 | 1 |
| scaled | 20 | 11 |

- Its messages report an inner stall, with projected stationarity up to about 1.1.
- Its points lie up to 1.12 mean NLL above trust-constr's accepted point.
- Every one reports `converged=False`, so the reporting is truthful, but the default solver misses the MLE.
- Not seen at orders 3 or 6, nor on exact data.

## Rerun

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
.venv/bin/python research/trust-constr-start-remeasure/run.py            # ~3 min
.venv/bin/python research/trust-constr-start-remeasure/out_of_matrix.py  # ~35 min
.venv/bin/python research/trust-constr-start-remeasure/summarise.py
```

Each fit runs in its own worker. The worker has a 90 s kill and an external RSS sample every 50 ms, as in `research/sparse-support-acceptance/run.py`. Every returned point is judged by the test checker's `accept`: strict verdict, convex KKT certificate and MFCQ certificate. The checker's problem is built from `tests/_likelihood_oracle.py` and independently constructed support and monotonicity rows. The results files record the base commit, source hashes and environment. After the runs, the three scripts were reformatted with `ruff format`, a layout-only change. Their recorded hashes are those of the unformatted files; the library and test-helper hashes are unaffected.

**Environment:** base `e155e03`, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, Apple M5 Pro arm64, macOS 26.6.2, one BLAS thread, serial runs.

**Limits:**
- Exponential base only, shift path only. Interaction fits stay on their own route (#211 never covered them).
- The out-of-matrix gaps compare against the best accepted point among its two solvers, not against R.
- Per-design outcomes of trust-constr can be sensitive to last-bit data changes, so read the counts, not individual designs.
