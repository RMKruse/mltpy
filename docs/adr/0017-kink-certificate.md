# ADR 0017 — Kink certificate for test-side acceptance of Laplace kink points

**Date:** 2026-12-07

**Status:** Accepted

**Contract:** the resolution of [Can a Clarke-stationarity certificate accept Laplace kink points?](https://github.com/RMKruse/mltpy/issues/268), on the discovery evidence of [Should restart ranking on Laplace kink fits compare F before verification?](https://github.com/RMKruse/mltpy/issues/267) (`research/laplace-kink-ranking/`)

**Implementation:** [Oracle smooth part and complex-step Jacobian of h on Laplace kink rows](https://github.com/RMKruse/mltpy/issues/270), [Kink certificate in the test checker, with the near-kink library label and a pre-registered holdout](https://github.com/RMKruse/mltpy/issues/271)

## Context

A *Laplace kink fit* (`GLOSSARY.md`) has exact rows whose `|h|` terms are
nonsmooth at `h = 0`. Its best point can lie there, and no first-order check
applies: the strict checker and the MFCQ certificate put such a point
`out of class` (ADR 0011, Decision 3). The library calls it `unverified` only
when `laplace_differentiable` finds a row within summation roundoff of 0.

#267 found the cost. On 32 truncated kink fits (auglag 6, SLSQP 10,
trust-constr 16), the returned point is `verified` while the same search held
a feasible point lower by 5.7e-4 to 0.14 per unit weight. Of the 30 lower
points captured, 25 lie on the kink: 1–3 rows, with `|h|` from 1.5e-14 to
1.6e-9. Every returned point is far from it. The library calls 29 of the 32
lower points `rejected`, because at `|h| ≈ 1e-11` the smooth gate applies and
fails. Ranking by F first was rejected (ADR 0008, amendment of 2026-12-07);
the missing piece is a nonsmooth first-order certificate.

The objective has the form `F = g + Σ wᵢ|hᵢ(θ)|`, with `g` and the `hᵢ`
continuously differentiable and `wᵢ > 0`. `|·|∘hᵢ` is Clarke regular (Clarke
1983, Theorem 2.3.10), and a positive sum of regular functions is regular,
with the sum rule holding as an equality. So
`∂F = ∇g + Σ wᵢ [−1, 1] ∇hᵢ` at a row on the kink, and `0 ∈ ∂F + N(θ)` is
equivalent to `F′(θ; d) ≥ 0` for every feasible direction `d`. Here Clarke
stationarity is directional stationarity, the strongest first-order condition.
Laplace fits have no support rows: their constraints are linear monotonicity
rows and pins.

## Decision

1. **A separate certificate.** A test-side *kink certificate*
   (`GLOSSARY.md`) returns `certified`, `not certified` or `out of class`. The
   verdicts of the strict checker, the convex KKT certificate and the MFCQ
   certificate never change. A point is accepted when the strict verdict is
   `accepted` or any of the three certificates says `certified`.
2. **Class.** Any Laplace likelihood the oracle covers (censoring,
   truncation, scaling, shift, interaction, weights), and an analytic
   calibration objective of the form quadratic plus `Σ wᵢ|aᵢᵀθ − cᵢ|`.
   Membership is read from the problem definition. A point with no *kink row*
   at any threshold is `out of class`, and the smooth certificates judge it.
   The class is mathematical, not the truncated designs where #267 saw the
   problem (ADR 0009).
3. **Kink rows.** At each activity threshold τ ∈ {1e-8, 1e-7, 1e-6}: the
   positive-weight exact rows with `|hᵢ| ≤ τ`, in absolute h (already on the
   standardised scale), whose `∇hᵢ` is non-zero on a free coefficient. A row
   the pins make constant is a constant, not a kink. A row with `|h|` between
   two thresholds is a smooth row, with gradient `wᵢ sign(hᵢ) ∇hᵢ`, at the
   tighter one. `_smooth_class` keeps its own 1e-8 cut for the MFCQ
   certificate's class.
4. **Gates.** At every threshold, ADR 0011's gates with one change. The BVLS
   multiplier refit gains kink columns `wᵢ ∇hᵢ / W` bounded in `[−1, 1]`, and
   it is fitted against `∇F_smooth / W`, the gradient with the kink rows'
   `|h|` terms removed. Stationarity ≤ 1e-6, dual ≤ 1e-8, complementarity ≤
   1e-6 and primal ≤ 1e-8 are unchanged. There is no kink complementarity
   gate: its natural form, `Σ wᵢ|hᵢ| / W`, is at most τ ≤ 1e-6.
   - **Constraint qualification:** on the constraint rows only. LICQ on the
     equality, pin and active inequality rows, otherwise MFCQ with
     t* ≥ 1e-3. Kink rows need none. s is box-bounded, so dependent or
     duplicate kink rows make s non-unique but keep its set compact, and MFCQ
     on the constraint rows bounds μ.
   - **Failure:** a failure at any threshold means `not certified`.
   - **Diagnostics:** the s values and how many lie strictly inside (−1, 1),
     rank and t*.
5. **Oracle.** The oracle evaluates `F_smooth` for a kink set the caller
   passes in, dropping those rows' `|h|` terms and keeping their `−log h′`.
   It differentiates `F_smooth` with `grad_richardson`, valid because the
   function is smooth near the point, and `∇hᵢ` by complex step, since h is
   analytic in θ. The gradient-agreement gate compares the oracle's smooth
   part with the library gradient less the kink rows' `wᵢ sign(hᵢ) ∇hᵢ`. As in
   ADR 0011, Decision 1, nothing here depends on library code.
6. **The library's near-kink label.** Today's roundoff override stays. In
   addition, a smooth-gate `rejected` at a point with a movable,
   positive-weight exact Laplace row at `|h| ≤ 1e-6` becomes
   `unverified: Laplace exact-row kink`. `verified` and `inconclusive` never
   move, and neither does the restart ranking. A smooth pass in the band is
   sound: s = ±1 lies in `[−1, 1]`. `rejected` claimed a demonstrated failure
   the evidence does not support. The change ships with the checker, so
   verdicts move once.
7. **First-order evidence only.** No second-order or uniqueness gate, as ADR
   0011, Decision 5 ruled for smooth fits. The smooth checkers accept saddle
   points too, and a certified kink point competes with a smooth verified
   point by F under the unchanged ranking.
8. **Validation.** The calibration adversaries, holdout corpus and criteria
   K1–K3 are pre-registered in the
   [resolution of #268](https://github.com/RMKruse/mltpy/issues/268). They
   are validity gates; the certificate's power is recorded but is not a gate.
   If K1–K3 pass, the certificate is adopted test-side whatever its power.
9. **Library reporting is unchanged** beyond Decision 6. The library gate
   issues no kink certificate; whether it should is a later decision, as the
   MFCQ certificate's was (ADR 0015).

## Considered options

- **Rank kink fits by F first.** Rejected in #267: it would return points the
  library calls `rejected`, and failure retries would still run.
- **Extend the MFCQ certificate's class.** Rejected. Its gates assume a
  gradient. A separate verdict keeps ADR 0011's evidence and calibration
  intact, as ADR 0011 did for ADR 0009.
- **A single band of 1e-8.** Rejected for the threshold sweep that every
  other activity decision uses. All 25 on-kink points of #267 lie within
  1.6e-9, so the tightest cut excludes none of them.
- **A constraint qualification on the kink rows.** Rejected: bounded
  weights need none, and requiring one would reject vertex optima, where
  p + 1 rows pass through `h = 0`.
- **A second-order gate on the kink manifold.** Rejected: it would hold kink
  points to a higher standard than smooth ones, and it needs oracle Hessians
  the checker lacks.
- **Library label: apply the wider band unconditionally.** Rejected: it would
  demote smooth-verified points with a row near 1e-7. **Leave the label to
  library adoption.** Rejected: it would move verdicts twice.
- **Power as a gate.** Rejected. A sound certificate that rarely fires is
  still correct; low power is evidence about the solvers, not about the
  certificate.

## Consequences

- Once #270 and #271 land, a kink point can be accepted test-side. The
  holdout's power decides which of two fog patches on the umbrella comes next:
  library adoption of the certificate, or a kink-aware polish for trust-constr
  points that stop short of the kink.
- Library verdicts change only from `rejected` to `unverified`, on near-kink
  Laplace points.
- `docs/dev/implementation-notes.md` and `CLAUDE.md` change with the
  implementation, not with this decision.

## Implementation record (2026-12-07, [#271](https://github.com/RMKruse/mltpy/issues/271))

The decision is implemented as written: `certify_kink` and `QuadraticKink` in
`tests/_solver_checker.py`, `accept` returning four verdicts, and the near-kink
label (`laplace_near_kink`, `_verify_point(near_kink=...)`). One evaluation
detail follows Decision 5 exactly but not literally. The oracle's `∇F_smooth`
over τ's kink set is Richardson of `F_smooth` over every positive-weight exact
row, plus each non-kink row's `sign(hᵢ) wᵢ∇hᵢ/W` by complex step. The two are
equal wherever those rows have h ≠ 0, and the first form keeps the stencil off
the other rows' kinks.

K1, K2 and K3 pass, so the certificate is adopted test-side (Decision 8).
On the holdout, K2's 36 certified convex points all lie within 1e-6 of the
best F (mlt 1.8.4 included). K3: the fits are bit-identical across the two trees, and
every moved label is `rejected` → `inconclusive` near the kink (3,523 candidate
labels and 216 returned labels on the holdout, and 91 gate calls in two suite
tests). Power: 14 of the 41 lower held kink candidates of #267's kind certify
(auglag 0/6, SLSQP 5/11, trust-constr 9/24). The rest stop short of the kink
(9 trust-constr candidates have no row within 1e-6, and others have a row just
outside the band or between thresholds), or fail the gradient gate by the
oracle's Richardson step error near C¹ Laplace truncation and censoring terms.
Evidence: `research/kink-certificate/`.

On that power, RMKruse decided on 2026-12-08 that the kink-aware polish comes
first (ADR 0008, amendment of 2026-12-08, [#273](https://github.com/RMKruse/mltpy/issues/273)),
and library adoption of the certificate waits for the power re-measured after it.
