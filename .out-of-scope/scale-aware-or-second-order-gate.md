# Scale-aware or second-order library gate

The library gate (`_convergence.verify`) stays first order. It checks absolute
stationarity of the F-scale gradient (≤ 1e-6), dual feasibility and
complementarity at three activity thresholds, plus a constraint qualification.
It has no scale-aware stationarity test, no second-order check and no stopping
test on predicted decrease.

This rejection rests on the evidence in #295, not on a ban. Read "Reopen when"
before treating a new report as a duplicate.

## What a first-order gate cannot see

A point can pass the gate and still lie far below the maximum. That happens
on a direction where the curvature is tiny: a gradient g along a direction
with curvature λ leaves about g²/(2λ) to gain. In #295, a scaled
`InteractionBasis` fit with two strata and one outlier, the gate verified
points 0.12 nats in total (5.2e-3 per unit weight) short of the best verified
point. Which of them a solver stopped at depended on gradient rounding.

That is a degenerate design. The outlier stretches the shared Bernstein
support to 30, while the other stratum's data stay in the bottom 12% of it.
The top coefficients of that stratum therefore reach its data only through
Bernstein weights of 6e-5, 2e-6 and 4e-8. The likelihood depends on c·B_k(y),
so a 1e-6 gate on c amounts to about 1e-2 on the scale where the data
respond.

## Why this is out of scope

- **Such fits are already flagged.** The search verifies two distinct
  objective values and emits `CompetingSolutionsWarning` (ADR 0007, Decision
  4), whose text names "weakly identified directions". On the #295 fit it
  fires for trust-constr and auglag alike, and
  `test_interaction_fit_survives_an_undefined_hessian` asserts that.
- **R stops further short.** R `mlt` 1.8.4 (alabama) on the same design
  reports convergence at NLL 39.2947, and an spg polish only reaches 39.2928.
  mltpy's verified points lie between 39.056 and 39.180. Under ADR 0007,
  Decision 5, a lower verified NLL than R's is a documented divergence, not a
  defect.
- **A stronger gate is a new algorithm.** A scale-aware stationarity measure
  needs a choice of scale per coordinate. A second-order check needs reliable
  reduced Hessians on every path. Either would need an ADR, a corpus study and
  a re-measurement of every verdict. ADRs 0011, 0017 and 0018 each rejected a
  second-order gate, and their reasons still hold.

## Reopen when

- A verified point lies more than 1e-4 nats per unit weight below a better
  verified point on the same fit, and **no** `CompetingSolutionsWarning`
  fires. That would be a gap in the existing safeguard, so a bug.
- The same thing shows up on a well-posed fit, where every coefficient is
  well loaded on the data.

## Prior requests

- #295: "Gate verifies points far short of the maximum on a flat ridge
  (scaled interaction outlier fit)"
