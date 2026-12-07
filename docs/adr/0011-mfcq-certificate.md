# ADR 0011 — MFCQ certificate for test-side acceptance

**Date:** 2026-11-21

**Status:** Accepted

**Contract:** the resolution of [Can the degenerate support MLE of the nonzero-offset exponential interval designs be accepted?](https://github.com/RMKruse/mltpy/issues/225), on the evidence of [Re-measure the nonzero-offset exponential interval designs after the fixes](https://github.com/RMKruse/mltpy/issues/212) (`research/exp-offset-remeasure/`) and `research/degenerate-support-mle/`

**Implementation:** [Feasible-side oracle derivative at an active exponential support row](https://github.com/RMKruse/mltpy/issues/235), [MFCQ certificate in the test checker](https://github.com/RMKruse/mltpy/issues/236)

## Context

On the four `coverage_interval_shift_{False,True}_offset_{-0.2,+0.2}` designs
(exponential base, scaling, interval censoring, constant offset ±0.2), every
solver now reaches one feasible point from every start: θ₀ = −offset, β = 0,
γ = 0, with F = 1.609487056763. This is the known cost of the lower-support-end
rule (ADR 0005 Decision 1). The likelihood pushes every lowest-bin h(a|x_i) to
its bound. With a constant nonzero offset and varying covariates, all rows can
sit there together only at β = γ = 0. At that point all 150 support rows and
one monotonicity row are active, with rank 3, or 4 with a shift block. No point
was accepted, for two reasons:

- **Oracle branch.** The ported oracle (`tests/_likelihood_oracle.py`) applies
  R `pexp` semantics to censored exponential terms once Re h ≤ 0. At an active
  support row that is also a row's lower endpoint, it drops the score
  −f(h_lo)/P whenever rounding puts h_lo below 0. Both audits prescribe the
  one-sided, feasible-side derivative there (likelihood-math audit L1; solver
  audit, checker method notes). The port dropped that rule.
- **Rank.** The strict checker accepts on first-order KKT conditions with a
  full-rank active Jacobian, and it has no second-order test for any fit. Full
  rank plays the role of a constraint qualification (LICQ). ADR 0009 waived it
  only in a proven-convex class, and these designs are scaled and
  interval-censored, so they are outside that class.

The evidence for the 56 points (`research/degenerate-support-mle/`), with a
feasible-side oracle:

- **First order.** Every residual gate passes at τ = 1e-8, 1e-7 and 1e-6.
  MFCQ holds with LP margin t* = 0.82–1.0 at every threshold. The multiplier
  set is bounded (dimension 147–148) and contains a strictly positive
  multiplier.
- **Second order.** The critical cone is the 3-dimensional subspace of
  θ₁…θ₄ with θ₁ = θ₂. The Hessian of the Lagrangian restricted to it has
  smallest eigenvalue 0.1207. Each point is a strict local minimiser.
- **γ-profile.** γ is scalar, and each fixed-γ problem is convex. 203 slices
  were solved and confirmed by their KKT conditions; none in [−6, 6] beats
  γ = 0, and the profile has a kink at 0.
- **R.** mlt's likelihood and scores agree with mltpy's to 4.3e-13. An
  explicit-constraint `alabama::auglag` fit on mlt's likelihood reaches the same
  vertex from 60 starts. R's own `mlt()` has no support rule and leaves 124–149
  support rows negative; that is the divergence ADR 0005 records.
- **Breadth.** 62 of 133 scaled exponential fits put every support row on its
  bound and report `converged=False`: every fit with a constant nonzero offset,
  or with a zero offset plus a shift block. With library derivatives, MFCQ
  (t* ≥ 0.097) and the second-order condition hold in all of them.

## Decision

1. **Oracle branch.** At a censored exponential endpoint with
   −1e-8 ≤ Re h ≤ 0, the oracle takes the derivative from the feasible side:
   the smooth extension log(e^{−h_lo} − e^{−h_hi}) for an interval's lower
   endpoint, and −h for a survival term. Values keep `pexp` semantics, and
   nothing changes below the band. The band is the checker's own
   primal-feasibility tolerance, not the library's `_EXPON_SUPPORT_TOL`. On the
   feasible set the likelihood equals the smooth extension, so the KKT
   conditions are the extension's. This is a test-only change.
2. **A separate certificate.** A test-side *MFCQ certificate* (see
   `GLOSSARY.md`) returns `certified`, `not certified` or `out of class`. The
   strict checker's verdicts, including `inconclusive`, never change, and
   neither do the convex KKT certificate's. A point is accepted when the strict
   verdict is `accepted`, the convex certificate's is `certified`, or the MFCQ
   certificate's is `certified`. All verdicts are recorded.
3. **Class.** Every problem whose objective is smooth on its feasible set. That
   covers any smooth base, any censoring, truncation, scaling, shift or
   interaction, and linear or nonlinear rows. Censored exponential terms are
   smooth there through Decision 1. A positive-weight Laplace row at h = 0 is
   `out of class`. Membership is read from the problem definition, never from
   library flags.
4. **Gates.** ADR 0009's gates, unchanged, minus only the rank veto. At each of
   τ = 1e-8, 1e-7 and 1e-6 the certificate also requires MFCQ: linearly
   independent active equality and pin gradients, and an LP margin
   t* = max{t : a_i·d ≥ t on the normalised active inequality rows, the equality
   rows hold with equality, −1 ≤ d ≤ 1} at or above a floor calibrated in the
   implementation ticket. A failure at any threshold means `not certified`.
   Ranks, singular values and t* are diagnostics.
5. **First-order evidence only.** It is the standard that strict acceptance
   applies to regular fits, with MFCQ in place of LICQ. Under MFCQ, KKT is
   necessary at every local minimum and the multiplier set is compact, so the
   residual gates keep their meaning when active rows are dependent. It claims
   no local or global optimality and establishes no objective-gap bound. The
   second-order and γ-profile evidence above supports these designs; it is not
   a gate.
6. **Library reporting is unchanged.** `converged=True` still requires the
   library gate. Whether the library issues the convex KKT certificate, the
   MFCQ certificate or neither is
   [Should the library gate issue the convex KKT certificate or the MFCQ certificate?](https://github.com/RMKruse/mltpy/issues/227).
7. **Disposition.** The umbrella's re-measurement completion item is satisfied
   when the MFCQ certificate ticket replays the four designs and their returned
   points come out `certified`, while the library still reports
   `converged=False`. If they do not certify, the item remains an explicit
   blocker.

## Considered options

- **Keep the fits unverified (#213's rule for nonconvex classes).** Rejected.
  Every gate passes, MFCQ holds with a margin of at least 0.82 and each point is
  a strict local minimiser. The rank veto stands in for a constraint
  qualification and is stronger than first-order evidence needs.
- **MFCQ plus a second-order check.** Rejected. It would hold fits with
  dependent rows to a higher standard than regular nonconvex fits, and it needs
  oracle Hessians that the checker lacks.
- **Accept the four designs on the research evidence alone.** Rejected: a
  certificate's class is mathematical, not a list of designs (ADR 0009).
- **Other oracle branches.** Deciding by row structure was rejected: at an
  infeasible point the value would no longer be the model's likelihood.
  Borrowing the library's 1e-7 band was rejected because the oracle would then
  depend on a library constant. Leaving the oracle unchanged was rejected
  because no fit could ever pass when an active support row is also an
  observation's lower endpoint.

## Consequences

- Once both tickets land, the 56 points are expected to certify: with the
  feasible-side oracle they pass every residual gate, with MFCQ margins of
  0.82–1.0.
- "Accepted points" in the sparse-support ticket
  ([#210](https://github.com/RMKruse/mltpy/issues/210)) now include MFCQ
  `certified`.
- The 62 all-active scaled exponential fits keep `converged=False` and a
  `ConvergenceWarning` until #227 decides otherwise.
- ADR 0009 is amended to name the third verdict. Its own class and gates are
  unchanged.
- The validation criteria are in the implementation tickets.

## Amendment (2026-11-29, [#236](https://github.com/RMKruse/mltpy/issues/236)) — the calibrated floor

The implementation sets the floor of Decision 4 at t* ≥ 1e-3. On the
checker's normalised rows t* is at most about 1, and any multipliers that meet
stationarity with residual r satisfy Σμ ≤ (‖G‖₁ + ‖r‖₁) / t*, so the floor
bounds the multiplier mass by 1e3 (‖G‖₁ + ‖r‖₁). The calibration points lie
two decades or more on either side:

- t* = 0 for the failed-CQ singleton and for two opposing rows, and t* = 1e-6
  for the singleton at x = −1e-6, a point the strict checker accepts with a
  multiplier of 1e6;
- t* ≥ 0.097 at every point the certificate certifies: 0.8218–1.0 for the
  four designs, 0.097–1.0 for the 62 all-active scaled exponential fits, and
  at least 0.34 at every strict acceptance in the test suite.

The class follows the library's Laplace rule (#205): only a positive-weight
exact Laplace row on its kink is out of class, since censored Laplace terms
are continuously differentiable at h = 0. Exponential ordinal cutpoints are
out of class, because no support row keeps them on one side of the kink. As
Decision 7 requires, the four designs' 56 returned vertex points come out
`certified` and the rejected trust-constr point `not certified`. The library
still reports `converged=False`. Details, the calibration table and the
corpus record are in the implementation notes, "Test-side acceptance", and in
`research/mfcq-certificate/`.

## Amendment (2026-11-30, [#227](https://github.com/RMKruse/mltpy/issues/227)) — library adoption

[ADR 0015](0015-mfcq-library-gate.md) supersedes Decision 6. The library gate
accepts MFCQ, with the same margin, as a second constraint qualification
beside full rank. A point it passes through MFCQ is `verified`, with
`converged=True`. The test-side certificate is unchanged: its class, gates and
floor stay as they are, and it remains the independent check. Once
[Library gate verifies rank-deficient fits under MFCQ](https://github.com/RMKruse/mltpy/issues/247)
lands, the four designs of Decision 7 are expected to report
`converged=True`.

## Amendment (2026-12-07, [#268](https://github.com/RMKruse/mltpy/issues/268)) — a fourth verdict

[ADR 0017](0017-kink-certificate.md) adds a test-side *kink certificate* for
points of a Laplace kink fit with kink rows. A point is accepted when the
strict verdict is `accepted` or the convex KKT, MFCQ or kink certificate says
`certified`. This certificate's class, gates and floor are unchanged: a
positive-weight exact Laplace row on its kink is still `out of class` here.
