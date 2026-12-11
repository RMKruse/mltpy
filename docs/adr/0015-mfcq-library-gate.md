# ADR 0015 — MFCQ in the library gate

**Date:** 2026-11-30

**Status:** Accepted

**Contract:** the resolution of [Should the library gate issue the convex KKT certificate or the MFCQ certificate?](https://github.com/RMKruse/mltpy/issues/227), decided with RMKruse on 2026-11-30, on the evidence of `research/mfcq-certificate/` and `research/degenerate-support-mle/`

**Implementation:** [Library gate verifies rank-deficient fits under MFCQ](https://github.com/RMKruse/mltpy/issues/247)

## Context

The library gate (`mltpy._convergence.verify`) returns `inconclusive` as soon
as the active Jacobian lacks full column rank at any of τ = 1e-8, 1e-7 and
1e-6. It does so before fitting multipliers. Full rank is how the gate checks
LICQ, its constraint qualification. Every consumer of the gate checks
`verdict == "verified"`: `converged`, the failure-retry stop, the candidate
ranking, the count of competing solutions, the profile-refit gate and the
warning on inference from an unverified fit (#229). A fit whose MLE puts
dependent rows on their bounds therefore reports `converged=False` with a
`ConvergenceWarning`. It runs every failure retry, ranks below verified
candidates and fails as a profile refit. This covers every exponential fit
whose support rows are all active, and 62 of 133 scaled exponential fits
(`research/degenerate-support-mle/structure/breadth.json`).

ADR 0009 and ADR 0011 adopted two certificates for test-side acceptance only
and left library adoption to #227:

- On the measured corpus, the MFCQ certificate accepts every point the convex
  KKT certificate accepts. Both split the 36 frozen sparse-support cells as 22
  certified, 11 not certified and 3 raising.
- The MFCQ certificate also certifies the 62 all-active scaled fits
  (t* ≥ 0.097) and the 56 vertex points of the nonzero-offset interval
  designs (t* ≥ 0.82). The convex certificate's class excludes both sets.
- The convex certificate alone certifies convex problems whose constraint
  qualification fails. The one known shape is a free coefficient squeezed
  between two equal fixed coefficients, whose two opposing rows give t* = 0.
  That case is #245, and no corpus point shows it.

Cost was measured on real all-active exponential fits (constant offset 0.2,
order 6; auglag, plus trust-constr at n = 10⁴):

| Active rows | BVLS per threshold | MFCQ LP per threshold | t*   |
|------------:|-------------------:|----------------------:|-----:|
| 1,002       | < 1 ms             | 2–8 ms                | 0.16 |
| 10,001      | 1 ms               | 19–22 ms              | 0.15 |
| 100,001     | 8 ms               | 0.21 s                | 0.14 |

These fits make 11–13 gate calls today. Most of those calls come from failure
retries, which run only because the fits never verify.

## Decision

1. **MFCQ only.** The library gate accepts MFCQ with a margin as a second
   constraint qualification. It does not issue the convex KKT certificate,
   which stays test-only (ADR 0009).
2. **Same verdict.** A point that passes through MFCQ is `verified`, and
   `converged=True`. MFCQ evidence has the same strength as LICQ evidence
   (ADR 0011, Decision 5), so it gets the same verdict, and no consumer
   changes. `verification` records `constraint_qualification` (`"LICQ"` or
   `"MFCQ"`), and on the MFCQ path also t* per threshold. Ranks remain
   diagnostics.
3. **Composition mirrors the test checker's `accept`.** A point is verified
   when the residual gates pass at all three thresholds and one of two
   conditions holds:
   - **LICQ:** the active Jacobian has full rank at all three thresholds.
     This is today's path, unchanged.
   - **MFCQ:** at all three thresholds, the equality and pin rows are
     independent and t* ≥ 1e-3.

   The MFCQ path runs only where the rank veto fires today. A rank-deficient
   point that does not pass stays `inconclusive`, with a reason naming what
   failed. This keeps "library-verified ⇒ test-accepted" true by
   construction. A per-threshold mix of LICQ and MFCQ was rejected because it
   could verify points the test checker does not accept. Requiring MFCQ of
   every fit was rejected because it would demote regular fits with small
   margins and charge every fit for an LP.
4. **Class.** ADR 0011's class: every problem whose objective is smooth on
   its feasible set, judged from the library's own inputs. A positive-weight
   exact Laplace row on its kink stays outside it (the existing #205
   override), and so do exponential ordinal cutpoints. Both stay
   `inconclusive` when rank-deficient. No class is restricted to the
   measured designs, because a certificate's class is mathematical
   (ADR 0009).
5. **Independence.** The library codes the floor, the LP (HiGHS with 1e-10
   feasibility tolerances) and the row normalisation itself. Their values
   equal the test checker's, but nothing is shared, and the test-side
   certificate remains the independent check.
6. **Cost.** One LP per distinct active set per gate call, with no size cap.
   An LP failure gives `inconclusive`, as a BVLS failure does.
7. **Inference.** Newly verified fits no longer emit the unverified-fit
   warning. ADR 0014's ridge warning and the non-positive-definite error
   remain where they apply. The covariance at a verified degenerate vertex is
   decided by #240, not here.

## Considered options

- **Keep today's reporting.** Rejected. The fits are first-order
  stationary at the same evidential standard as regular fits, yet they would
  keep running every failure retry and failing profile refits.
- **Both certificates.** Rejected. It adds a second code path and a
  library-side convexity check to gain one degenerate shape, and #245 removes
  that shape at its source.
- **Convex certificate only.** Rejected. It reaches only the unscaled
  sparse-support class and leaves the scaled fits and the interval designs
  unverified.
- **A separate `certified` verdict.** Rejected. If it set `converged=True`,
  every consumer would have to decide again whether it counts; if it did
  not, it would only relabel `inconclusive`.
- **A size cap on the LP.** Rejected. It is arbitrary, and it would exclude
  exactly the large designs this decision is for.
- **Waiting for the covariance decision (#240).** Rejected. "Unverified" is
  false for these fits; their covariance is a separate question with its own
  warning.

## Consequences

- Fits whose active rows are linearly dependent now report `converged=True`
  when the gates and MFCQ hold. That is a deliberate change in status
  reporting, and the implementation's changelog entry records it.
- Such fits stop at the first verified attempt, rank as verified, count
  towards `CompetingSolutionsWarning` and pass the profile-refit gate.
- ADR 0011, Decision 6 and ADR 0009, Decision 5 are amended.
- The glossary gains "Constraint qualification". "Verified first-order
  convergence" now requires one, and "MFCQ certificate" names the library's
  use.
- Unscaled vertex fits report ridge-driven standard errors, about 378 for the
  basis coefficients and 1000 for β at n = 10³. Scaled vertex fits raise the
  non-positive-definite error. #240 decides what they should report. *(Decided:
  they follow R, ADR 0014, Decisions 5–8.)*
