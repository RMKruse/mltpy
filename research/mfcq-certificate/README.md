# Corpus record of the MFCQ certificate

Evidence for
[MFCQ certificate in the test checker](https://github.com/RMKruse/mltpy/issues/236)
(ADR 0011). Each point goes through `accept` in `tests/_solver_checker.py`, which
records the strict verdict, the convex KKT certificate's and the MFCQ
certificate's. It also records the MFCQ margin t* at τ = 1e-8, 1e-7 and 1e-6,
with the floor at 1e-3. **This is recorded evidence, not acceptance of those
fits.** Library reporting is unchanged: every fit below that the library reported
`converged=False` still does.

Base `3bbb094` plus the certificate change (the checker's sha256 is in
[`results.json`](results.json)). Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
macOS arm64, one BLAS thread. Fitting took 66 s for the sparse-support cells and
51 s for the breadth refits.

| Set | Points | Strict | Convex | MFCQ | t* |
|---|---:|---|---|---|---|
| Nonzero-offset exponential interval designs, common vertex | 56 | inconclusive (rank) | out of class | **certified** | 0.8218 / 1.0 / 0.8475 / 1.0 per design |
| Nonzero-offset exponential interval designs, trust-constr start at its evaluation limit | 1 | rejected | out of class | not certified | no active row |
| Frozen sparse-support cells, refitted | 22 | inconclusive (rank) | certified | certified | 1/3 (shift), 0.2 (interaction) |
| Frozen sparse-support cells, refitted | 11 | inconclusive (rank) | not certified | not certified (residuals at τ = 1e-8, or 1e-8 and 1e-7) | 0.2 |
| Frozen sparse-support cells, start `perturbed_1_r0.1`, no restarts | 3 | raising: no finite feasible candidate | none | none | none |
| All-active scaled exponential fits, class C (constant nonzero offset) | 45 | inconclusive (rank) | out of class | certified | 0.155–1.0 |
| All-active scaled exponential fits, class D (zero offset plus a shift) | 17 | inconclusive (rank) | out of class | certified | 0.097–0.668 |

- **The four designs** (ADR 0011, Decision 7). These are the 57 returned points of
  `research/exp-offset-remeasure/results.json`, as saved, built by that harness.
  All 56 points at θ₀ = −offset, β = γ = 0 are certified, with t* equal to
  fact 1 of `research/degenerate-support-mle/structure/` to four digits. Their
  stationarity is at most 4.1e-7. The rejected point is not certified on its
  residuals. This satisfies the umbrella's re-measurement completion item; the
  library still reports `converged=False` for all four designs.
- **Sparse-support cells.** The worker of
  [`sparse-support-acceptance/run.py`](../sparse-support-acceptance/run.py)
  refits the 36 cells on the code under test (trust-constr, the frozen data and
  starts), as [`convex-kkt-certificate/`](../convex-kkt-certificate/README.md)
  does. The result is 22 certified, 11 not certified and 3 raising, the convex
  certificate's split cell by cell. Every cell is convex and in both classes,
  and the margin never decides. Every strict verdict reproduces the worker's own
  `check`.
- **Breadth.** The 62 fits of
  [`breadth.json`](../degenerate-support-mle/structure/breadth.json) whose
  support rows are nonlinear and all active (classes C and D) are certified,
  both at the saved points and after a refit of each design with `breadth.py`'s
  own call on the code under test. The refits move θ by at most 2.4e-10, and
  every refit still reports `converged=False` with library verdict
  `inconclusive`. The checker problem is built independently: the oracle, the
  monotonicity rows and the nonlinear support rows of ADR 0005, normalised at
  the package start. Its t* equals the #225 library-row t* to 1.1e-16, and the
  largest stationarity is 1.4e-10.

The smallest margin, 0.097 (`scaled_zero_n1000_s1`), is two decades above the
floor. For the floor's calibration and the adversaries, see the implementation
notes, "Test-side acceptance", and the ADR 0011 amendment.

Run from the repository root (about three minutes):

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONWARNINGS=ignore \
  .venv/bin/python research/mfcq-certificate/replay.py
```
