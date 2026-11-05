# Sparse support-row acceptance checkpoint

The CSR representation removes the measured memory failure. **The implementation
is not acceptance-complete.** Resource compliance does not certify the returned
point or its convergence flag. This checkpoint covers
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210)
under the accepted
[resource contract](https://github.com/RMKruse/mltpy/issues/185#issuecomment-6616292601).

## Reproduce

From the repository root, with the dev environment active:

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python research/sparse-support-acceptance/run.py
```

The harness reads the historical corpus and saved starts without modifying them.
It replays all 36 memory-limit cells, each in a separate worker, followed by the
scaled n=10,000 and shift n=100,000 probes from the original sparse investigation.
The parent samples worker RSS externally with `ps` every 50 ms, kills over-budget
workers, and asserts the resource budgets. Workers spawn no subprocesses.
The 90-second wall cap includes startup and independent verification. Only the
growth probe omits quality verification, matching its resource-only criterion.
This monitor requires permission to inspect processes on macOS.

[`results.json`](results.json) records every returned point, gate summary,
sampled peak RSS, wall time, code hash, environment and corpus data hash.
The worker log is scratch output. The script's exit status checks resources;
the per-record `gate` fields must be inspected separately for numerical acceptance.

## Evidence

Measured on base `6f87ab5`, with the optimizer source hash in the results file:
Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS arm64; one BLAS thread.

| Workload | Maximum sampled RSS | Maximum worker wall time | Resource criterion |
|---|---:|---:|---|
| All 36 historical n=10,000 shift/interaction cells | 153.72 MiB | 2.46 s | <1 GiB, <90 s: pass |
| Scaled n=10,000 probe | 150.59 MiB | 6.04 s | <1 GiB, <90 s: pass |
| Shift n=100,000 growth probe | 649.09 MiB | 15.72 s | <2 GiB: pass |

These are sampled RSS measurements, not an allocator-level peak guarantee or a
speed comparison against R. All 38 workers exited successfully. The original
dense 10,000-row failures were not rerun: the saved corpus already records them.

The 36 corpus certificates are **18 rejected and 18 inconclusive; none accepted**.
All report raw `converged=True`. Same-parameter mean-NLL errors are at most
1.67e-16; normalized gradient errors are at most 1.00e-15. Thus the observed
failures are in convergence/certification, not an oracle/library disagreement.

- Default interaction seed 0: stationarity 0.3284 despite raw `gtol` success.
  Barrier-biased rows are not close enough to count as active at any of the
  three checker thresholds. The already-approved interaction barrier correction
  and final gate belong to
  [converged=True only after the independent first-order gate passes](https://github.com/RMKruse/mltpy/issues/203).
- Default shift seed 0: stationarity 5.87e-9 and complementarity 8.49e-8 at the
  central activity threshold, but a rank-deficient active Jacobian prevents
  certification. Its positive constant offset can put all observation-wise
  support rows on the same boundary. This requires an explicit acceptance
  decision; these certificates have not been reclassified as accepted.
- Scaled probe: raw success, stationarity 7.03e-6, rank-deficient certificate.
  Truthful status remains incomplete even though its resource budget passes.

## Fast checks and regression limits

The new test module has 44 passing cases: a solver/link/path routing matrix,
the undefined-start Hessian fallback, and dense/sparse comparisons checked with
the ported independent oracle and checker. The comparisons include the existing
explicit-constraint exponential offset R fixture. At `tol=1e-13`, both dense and
sparse points pass every gate and their mean NLLs differ by at most 1e-9.
The R fixture additionally retains its valid likelihood comparison. These tight
small-problem checks do not establish default-tolerance corpus acceptance.

The unchanged base has 36 test failures from the objective-normalization draft.
The final sparse draft run has 4,661 passed, 38 failed, 36 skipped and four
xfails (43.81 s). It adds two failures, with no thresholds relaxed:

- `TestFitRespectsSupport.test_solvers_agree`: interaction trust-constr returns
  logLik -3.7576658294 versus auglag -3.7555954554 (gap 0.0020703740;
  permitted absolute gap 0.001). A temporary barrier-at-`tol` probe reduces the
  gap to 2.76e-5. That probe is not a production change or full gate acceptance.
- `test_weight_sweep[exponential-trust-constr]`: a 1e-8 weight multiplier changes
  gamma by 1.22e-4 (permitted 2e-5). All five tested scales exit on `xtol`, not
  verified first-order convergence; central stationarity ranges from 2.91e-7
  to 1.12e-5, and their certificates are rank-deficient. Their mean-NLL spread
  is only 5.35e-10, which does not justify removing the parameter check.

Ruff, format checking and strict source mypy pass. Sphinx reports `build succeeded`
with exit 0; its notebook-kernel cleanup emits sandbox permission noise and
font-cache warnings. Full suite logs are in `/private/tmp/mltpy-210-baseline.log`
and `/private/tmp/mltpy-210-pytest-final.log` on the task host.

Keep the implementation issue open. Do not infer acceptance from a raw SciPy
status, waive the rank condition, change defaults, or land this checkpoint as a
completed resource contract. The existing objective/convergence work and the
[rank-deficient acceptance decision](https://github.com/RMKruse/mltpy/issues/213)
must settle the outstanding evidence.
