# ADR 0009 — Convex KKT certificate for test-side acceptance

**Date:** 2026-11-19

**Status:** Accepted

**Contract:** the resolution of [Should a validated rank-aware certificate supplement sparse-support acceptance?](https://github.com/RMKruse/mltpy/issues/215), on the evidence of [Can a rank-aware independent certificate validate the frozen sparse-support fits?](https://github.com/RMKruse/mltpy/issues/214) (`research/rank-aware-certificate/`)

**Implementation:** [Convex KKT certificate in the test checker](https://github.com/RMKruse/mltpy/issues/226)

## Context

The independent test checker (`tests/_solver_checker.py`) and the library gate
(`mltpy._convergence.verify`) both return inconclusive when the active
constraint Jacobian lacks full column rank at any activity threshold. On
unscaled exponential designs with a constant offset, the MLE puts every
observation-wise support row on its bound at once: the n = 10,000 shift corpus
has 10,001 active rows of rank 3. Under the rank rule no fit of such a design
can be accepted, however accurate. The sparse-support criterion "return
accepted points" (#210) was therefore unattainable by construction, and #213
had kept full acceptance blocked rather than accept on resource compliance.

For a convex objective with affine constraints, the KKT conditions with
nonnegative multipliers over every row prove a global minimum. No constraint
qualification, row independence or multiplier uniqueness is needed (Boyd &
Vandenberghe, *Convex Optimization*, §5.5.3; derivation in the #214 report).
The unscaled, untruncated exponential problem with exact and right-censored
rows is convex. The rank veto had also hidden real failures: the frozen
`106cb8c` points passed the residual gates only at the loosest threshold.

## Decision

1. **A separate certificate.** A test-side *convex KKT certificate* (see
   `GLOSSARY.md`) may establish an accepted solution. It returns `certified`,
   `not certified` or `out of class`; the strict checker and its honest
   `inconclusive` are unchanged. A point is accepted when the strict verdict is
   `accepted` or the certificate's is `certified`. Both verdicts are recorded.
2. **Class.** Exponential base; unscaled; untruncated; every positive-weight
   row exact or right-censored; shift or interaction; affine rows only
   (monotonicity, support, bounds, pins); every positive-weight observation's
   h strictly inside the support. Membership is read from the problem
   definition, never from library flags; anything else is `out of class`,
   whatever its residuals. The class is mathematical, not a list of designs.
   Interval or left censoring and other log-concave bases need their own
   written proof and calibration first. Scaled and truncated fits are
   nonconvex and stay out.
3. **Gates.** The strict checker's gates, unchanged, minus only the rank veto:
   oracle agreement (same-parameter F ≤ 1e-9, gradient atol 1e-7 / rtol 1e-6),
   then over every original row primal ≤ 1e-8, dual ≤ 1e-8, stationarity
   ≤ 1e-6 and complementarity sum ≤ 1e-6, at each of τ = 1e-8, 1e-7, 1e-6.
   A failure at any threshold means `not certified`. Ranks and singular values
   are diagnostics only.
4. **No objective-gap bound.** Floating-point residuals do not bound the gap,
   and no distance or dual bound is established. This is a stated limitation,
   the same evidential standard as strict acceptance.
5. **Library reporting is unchanged.** `converged=True` still requires the
   library gate, so an accepted solution can report `converged=False`. Whether
   the library gate should issue the certificate is a separate decision,
   [Should the library gate issue the convex KKT certificate?](https://github.com/RMKruse/mltpy/issues/227),
   taken only after the test-side certificate is validated.

## Considered options

- **Keep strict acceptance; the fits stay unverified.** Rejected: the
  sparse-support criterion stays unattainable, and the remediation could only
  complete by waiving numerical acceptance.
- **Relax the strict checker in place.** Rejected: it would lose the honest
  `inconclusive` that #213 requires.
- **Adopt in the library gate at once.** Deferred: it changes `converged`,
  warnings, restart early stop, candidate ranking and profile-refit gating, at
  an unmeasured BVLS cost on about 10⁴ dependent rows.

## Consequences

- Replaying the 36 frozen cells at `0ee83e9`
  (`research/rank-aware-certificate/current-head/`): 18 shift and 4
  interaction points pass every residual gate at all three thresholds and fail
  only on rank; 11 interaction points pass only at the looser thresholds; 3
  shift starts raise for lack of a feasible candidate. Once validated, the
  certificate would certify those 22 points; the other 14 remain
  sparse-support work.
- The nonzero-offset exponential interval designs are scaled and
  interval-censored, so they are out of class; their acceptance is decided by
  #225.
- The validation criteria are in the implementation ticket.

## Amendment (2026-11-21, [#225](https://github.com/RMKruse/mltpy/issues/225))

[ADR 0011](0011-mfcq-certificate.md) adds a third verdict, the *MFCQ
certificate*. A point is now accepted when the strict verdict is `accepted`,
this certificate's is `certified`, or the MFCQ certificate's is `certified`.
This certificate's class, gates and verdicts are unchanged. The
nonzero-offset exponential interval designs stay out of its class, and their
acceptance goes through the MFCQ certificate.

## Amendment (2026-11-30, [#227](https://github.com/RMKruse/mltpy/issues/227))

[ADR 0015](0015-mfcq-library-gate.md) resolves Decision 5: the library gate
does not issue this certificate. It accepts MFCQ instead, which covers every
point this certificate certifies on the measured corpus. This certificate
stays test-only; its class, gates and verdicts are unchanged.
