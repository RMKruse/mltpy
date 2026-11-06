# Final first-order convergence verification

Evidence for [converged=True only after the independent first-order gate passes](https://github.com/RMKruse/mltpy/issues/203), under the optimizer remediation implementation umbrella.

The production gate recomputes the actual returned point's original likelihood
and gradient after polishing, independently of backend termination. It uses the
agreed canonical scales, BVLS multiplier refits, three activity thresholds and
rank sensitivity checks. The independent test oracle remains separate from
production code. Nothing projects the point, changes solver trajectories or
alters restart ordering.

## Evidence

- `tests/test_convergence_gate.py`: 154 checks, including forced raw success at
  nonstationary points and raw failure at stationary points on all three
  solvers; analytical normal/Laplace optima; comparison with the independent
  calibrated checker on every supported model path; finite likelihood,
  feasibility boundaries, equality pins/bounds, monotonicity, linear/nonlinear
  support with offsets; summed complementarity; multiplier signs; rank/activity
  sensitivity; post-polish verification; and original SciPy status retention.
- `tests/fixtures/convergence_reporting.json`: all 15 frozen returned-point
  reporting fixtures from the start-contract investigation. The 12 BFGS false
  successes and three exact-route zero-offset scaled fits are nonconverged.
  Each fixture retains its source case, route, common anchor, data hash and
  original message/status. Tests reconstruct and verify each data hash.
- `results.json`: every historical raw-success / rejected returned point from
  the solver audit and mandatory corpus is replayed through the new public fit
  verification, with the solver leaves replaced by the frozen point. All 828
  remain nonconverged: 751 rejected, 32 inconclusive and 45 now rejected at the
  existing interaction/truncation input boundary. No corpus point is refitted;
  this tests truthful reporting, not improved solving or full audit acceptance.

The frozen replay uses existing historical generators and raw point records.
It asserts completeness of the original solver-audit replay, that all replayed
parameters stay unchanged, and that no old false success verifies. Independent
mathematical calibration and production behavior are compared in the tests,
which import neither the research harness nor the production checker as their
oracle.

## Cost

On `interactions_03_s0` (n=10,000, 37 parameters), SLSQP with seed 0 and current
defaults passed verification. After one warmup, five public fits had median
424.3 ms, with median **0.507 ms** inside the final gate (including recomputation
of original likelihood/gradient), about **0.12%** of public fit time. The
historical public-fit measurement was 356 ms; these are different code versions
and timing runs, not a speedup claim or a budget. All samples, environment,
thread settings, base commit and implementation source hashes are in
`results.json`. The interaction fit reuses its existing tensor designs.

## Compatibility and limits

Convergence status is intentionally stricter and independent of raw success;
fits that fail regularity or have dependent active constraints stay
inconclusive. The existing exponential-with-covariates test now asserts that
distinction while retaining its original likelihood-parity tolerance.

The Cox R comparisons are already seed-sensitive on the unchanged base
`74d9323`. `cox-seed-comparison.json` compares seeds 0–5: every fitted parameter
and likelihood is bit-identical before/after this change. Seed 0 misses the
existing coefficient parity tolerance on both versions; seeds 1–5 pass. Initial
full-suite runs exposed that existing variability. The R parity fixtures now
use a deterministic, independently verified SLSQP fit at unchanged tolerances,
and the seed-0 default auglag case remains an explicit rejected-convergence
regression. This gate does not fix active-set precision. The separate active-set
polish ticket retains that scope.

Laplace classification is point-specific: movable positive-weight exact rows
at zero require a nonsmooth checker; rounding cancellation within a forward
summation error bound is unresolved. Zero-weight rows, transformations fixed
by pins and zero censored endpoints alone do not block smooth first-order
verification. No nonsmooth checker or Hessian/inference guarantee is added.

Restart ordering, attempt diagnostics, the wider Laplace/profile acceptance
matrices and active-set polishing remain separate implementation tickets. R was
not rerun: the full suite uses the existing valid reference fixtures. Python
3.12 and hosted CI were not tested; local verification used Python 3.13.13,
NumPy 2.5.4 and SciPy 1.18.1.

## Repository checks

- Unchanged base: 4,793 passed, 36 skipped, 2 xfailed.
- Final full suite: **4,948 passed, 36 skipped, 2 xfailed** (57.60 s).
- Ruff check and format check: pass; formatting changes nothing.
- Strict mypy on `src/mltpy`: pass.
- Sphinx `-E -b html -W --keep-going`: pass, including notebook execution.
  The first sandboxed build succeeded with kernel-cleanup permission errors;
  the clean build outside the sandbox eliminated those errors.
- Frozen corpus replay and its self-checks: pass.

## Reproduction

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python research/convergence-verification/run.py
pytest tests/test_convergence_gate.py -q
```

`run.py` overwrites only its own `results.json`. Production never imports it.
