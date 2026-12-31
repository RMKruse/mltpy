# ADR 0010 — Fixed coefficients: zero covariance, no interval

**Date:** 2026-11-20

**Status:** Accepted

**Contract:** the resolution of [What should a profile interval be for a coefficient fixed by lower/upper?](https://github.com/RMKruse/mltpy/issues/223); Decision 12 is the resolution of [Should the feasible range and forced coefficients cover the scaled exponential support rows?](https://github.com/RMKruse/mltpy/issues/269)

**Implementation:** [Fixed coefficients are not estimated: pin-aware covariance, nan intervals and free-only degrees of freedom](https://github.com/RMKruse/mltpy/issues/231), [Constraint rows that touch only fixed coefficients are validated and dropped](https://github.com/RMKruse/mltpy/issues/232), [Profile intervals respect fixed coefficients](https://github.com/RMKruse/mltpy/issues/233), [Coefficients forced onto the support floor are fixed, and profiles end at the feasible range](https://github.com/RMKruse/mltpy/issues/262), and [#243](https://github.com/RMKruse/mltpy/issues/243) (Decision 8), [#245](https://github.com/RMKruse/mltpy/issues/245) (Decision 9) and [#272](https://github.com/RMKruse/mltpy/issues/272) (Decision 12)

## Context

`OptimizerConfig.lower`, `upper` and `fixed_params` set coefficients before
fitting, but inference treated them as estimated. On a BoxCox order-4 fit with
`lower=-3.0` (seed 8917, n = 120, at `01e38b5`), on all three solvers:

- `vcov()` inverted the full Hessian. θ0 got an SE of 0.177, and the free SEs
  were inflated: 0.484 for θ1 against R's 0.383.
- The Wald interval for the fixed θ0 was `[-3.347, -2.653]`.
- The profile on θ0 raised the pin-conflict `ValueError`, and `parm=None`
  aborted the whole call.
- AIC counted the pin: 486.647 against R's 484.647.

The profile refit also replaced a user's `fixed_params` with its own pin, so
it profiled a larger model and reported "better solution found". A user fit with
two equal adjacent fixed coefficients was always `inconclusive`: the
monotonicity row between them is a constant `0 ≥ 0` row, dependent on the pins.

R `mlt` 1.8.4 with `fixed=` returns a `vcov` for the free parameters only,
`NA NA` in `confint` for a fixed row (with or without `parm`), and a `logLik` df
that excludes fixed coefficients. Its free SEs equal `(Pᵀ H P)⁻¹` on the free
coordinates to 6 digits. `profile.tram` (`tram` 1.4.7) fails on any pinned fit,
so R offers no profile reference.

## Decision

1. **Fixed coefficient** (`GLOSSARY.md`): any coefficient set through `lower`,
   `upper` or `fixed_params`; by Decision 9, any coefficient
   monotonicity squeezes between two of them of equal value; and, by
   Decision 10, any coefficient whose feasible range under the pins and
   the linear constraint rows is a single point; Decision 12 extends this
   to the scaled support rows. Every rule below applies to all of them.
2. **Covariance.** `vcov()` conditions on the fixed coefficients in every
   `regularize` mode: `V = P (Pᵀ H P)⁻¹ Pᵀ`, where `P` selects the free
   coordinates. This equals the top-left block of the bordered KKT inverse
   with the pins as equality rows. The `(p+q, p+q)` shape aligned with
   `theta_` is kept, and fixed rows and columns are exactly zero, so a fixed
   coefficient's SE is 0. The free block equals R's `vcov`.
3. **Intervals.** `confint` returns `[nan, nan]` for a fixed coefficient for
   Wald and profile alike, with an explicit `parm` and with `parm=None`. It
   runs no refit and emits no warning. Under `parm=None` this silent `nan`
   differs from an inner-fit failure, which is `nan` with a
   `ConvergenceWarning`.
4. **Degrees of freedom** count only free coefficients (`n_free_params_`,
   `aic`, `bic`).
5. **`wald_test`** raises `ValueError` for a restriction row whose non-zeros all
   fall on fixed coefficients: a hypothesis about a constant is not testable.
6. **Profiles.** Each refit carries every user pin plus its own. For a free
   coefficient, the interval is the likelihood-ratio set inside the parameter
   space. Where monotonicity with a fixed basis coefficient c bounds the range,
   the bracket stops at c, and c is the endpoint when the likelihood ratio at c
   is still below χ²₁. No warning is given, as for coefficients tied by active
   monotonicity rows. Decision 11 extends this to every end of a
   coefficient's feasible range.
7. **Constant rows.** A constraint row that touches only fixed coefficients is
   validated, then dropped. This is an exact presolve: the feasible set is
   unchanged.
8. **Every coefficient fixed** (#243, decided with RMKruse on 2026-12-06).
   When the pins cover every coefficient, `optimize()` evaluates the pinned
   point, as R `mlt(fixed=)` does (convergence 0, `logLik` at the pins, df 0).
   This holds on every solver and for every pin source. θ is exactly the pins.
   No iterative solve, exploration start or failure retry runs. The gate
   certifies θ on full θ with the pins as equality rows. The result fields
   are the same on all solvers: `n_iter = 0`, one search record and no
   backend diagnostics. A nonfinite likelihood at the pins raises
   `RuntimeError`, as a fit with no usable candidate does. Before this
   decision, the `fixed_params` reduction on SLSQP and trust-constr gave
   SciPy an empty vector, which aborted the process. That included profile
   refits of the only free coefficient.
9. **Squeezed coefficients** (#245, decided with RMKruse on 2026-12-06).
   Monotonicity is the full first-difference matrix on θ_b on every
   non-interaction fit. So a free basis coefficient θ_k between two
   consecutive fixed basis coefficients of equal value c (l < k < r,
   c_l = c_r = c) satisfies c ≤ θ_k ≤ c on the whole feasible set. Such a
   *squeezed* coefficient is a fixed coefficient: it is derived from the
   user's validated pins in `_parameter_pins`, the single source, and
   `optimize()` pins it to exactly c on every solver. The presolve is
   exact, like Decision 7. Decisions 2–8 then apply to it unchanged, with
   no warning. The user's `OptimizerConfig` is not modified, and
   `lower = upper = c` squeezes every basis coefficient into Decision 8.
   Left free, θ_k's two monotonicity rows restrict to e_k and −e_k on the
   free coordinates, a rank-deficient active Jacobian, so the gate reported
   the constrained MLE `inconclusive` on every solver. ADR 0015's MFCQ does
   not rescue it, because no direction makes both rows strictly positive
   (t* = 0). A profile refit at a fixed neighbour's value squeezes the same
   way. Before this decision it was pinned only there (#233).
10. **Forced coefficients** (#257, decided with RMKruse on 2026-12-07). The
    *feasible range* of a coefficient (`GLOSSARY.md`) is the interval of
    values it takes on the feasible set given the pins. On a fit with linear
    exponential support rows (`h(lower|x_i) ≥ −offset_i`, ADR 0005, unscaled
    or with no nonlinear block) and at least one pin, `_parameter_pins`
    takes the linear constraint rows and computes each free coefficient's
    feasible range as min and max of θ_j by HiGHS LP over monotonicity, the
    linear support rows and the pins. A coefficient, basis or shift, whose
    range is at most 1e-8·max(1, |c|) wide is a fixed coefficient, pinned to
    exactly c, the value of the pin that bounds it. It stays the single
    source of pins, and the presolve is exact up to the gate's feasibility
    tolerance. Decisions 2–8 apply unchanged. No linear row has a non-zero
    on a scaling coefficient γ, so this decision never forces γ; the
    nonlinear scaled support rows are Decision 12's. Without a
    pin nothing can be forced (monotonicity leaves the top basis
    coefficient free above), so the LP never runs there, and every fit
    without linear support rows keeps Decision 9 alone, bit for bit. The
    pin set now depends on the data (X, offset), not only on the config.
    Witness: on the unconditional exponential fit (n = 40, order 3) the
    refit with θ1 pinned at the floor 0 forces θ0 = 0. The rows θ0 ≥ 0 and
    θ0 ≤ θ1 = 0 leave no interior, so MFCQ fails, and all three solvers
    report `inconclusive` at the same log-likelihood (−69.40). A user fit
    with `fixed_params={1: 0.0}` is the same problem. With one covariate of
    both signs and offset 0, θ0 = 0 forces β = 0 as well.
11. **Profiles end at the feasible range** (#257, decided with RMKruse on
    2026-12-07). Decision 6's rule applies at both ends of a coefficient's
    feasible range, not only at a fixed basis neighbour. On fits with
    linear support rows the range comes from Decision 10's LP; on every
    other fit it is today's `_profile_bounds`, bit for bit. The bracket is
    clipped at the end, and the end is the endpoint when the likelihood
    ratio there is still below χ²₁. Nothing warns, and an explicit `parm`
    does not raise. The nonlinear scaled support rows contribute ends only
    through Decision 12's relaxation. Where that is slack, or where no end
    is known, a pin past the true end stays an inner-fit failure, so an
    understated range is incomplete, never wrong. When θ̂_j lies past an end by at most 1e-8 (the
    gate's feasibility tolerance), the profile starts from the end; further
    out it is an inner-fit failure, as before. When θ̂_j is on an end, the
    side facing it needs no seed. If its SE is exactly 0, which happens
    where the active-set covariance holds θ_j on the bound, the far side is
    seeded with 1e-4·max(1, |θ̂_j|) and the existing doublings, with no
    warning. Before this decision the support-floor witness gave `nan`
    with a warning on the lower side of every basis coefficient on SLSQP
    and trust-constr. A ridge SE of about 500 put the first bracket point
    near −1500, past the floor that θ0 ≥ 0 and monotonicity impose. The
    upper side of θ0 also failed where θ̂0 = −8.5e-17, and auglag's zero SE
    for θ0 made the whole call raise. θ0's interval is now
    [floor, χ²₁/(2W)], with W the total weight, because ℓ_p is linear in θ0
    on the exponential base. R gives no reference: `tram`'s `profile.tram`
    profiles only `coef(tram)`, never basis coefficients.
12. **Scaled support rows bound the range by a tangent relaxation** (#269,
    decided with RMKruse on 2026-12-07). The scaled support rows
    `θ0·fᵢ + x_d,i·β ≥ −offsetᵢ`, `fᵢ = exp(0.5·x_s,i·γ)` (ADR 0005), are
    nonlinear, so Decisions 10–11 gave them no end and γ was never forced.
    Split γ into fixed components γ_F and free components γ_R, and let
    `κᵢ = exp(0.5·x_s,i,F·γ_F)` (1 when no γ is fixed). For θ0 ≤ 0,
    `e^u ≥ 1 + u` gives `θ0·fᵢ ≤ κᵢ·θ0 + 0.5·κᵢ·x_s,i,R·δ` with
    `δ = θ0·γ_R`. So every feasible point with θ0 ≤ 0 maps to a point
    (θ, β, δ) of the *relaxed rows*

        κᵢ·θ0 + 0.5·κᵢ·x_s,i,R·δ + x_d,i·β ≥ −offsetᵢ,   θ0 ≤ 0,

    with δ ∈ ℝ^{|R|} free. These enter Decision 10's HiGHS LP together
    with monotonicity and the pins. Ranges over the relaxed set enclose the
    true ones, so every end they give is valid. The relaxation is exact at
    γ_R = 0. When every γ is fixed, R is empty, and the rows are exactly
    linear in (θ0, β) for θ0 of either sign. Decision 10 then applies to
    them as written, without the row θ0 ≤ 0. The solver still receives the
    nonlinear block unchanged. Only the range LP uses these rows.
    - **Lower end of a basis coefficient θ_k:** min(L₋, L₊). L₋ is min θ_k
      over the relaxed rows. L₊ is min θ_k over monotonicity, the pins and
      θ0 ≥ 0, with no support rows; for θ0 itself L₊ = 0, a valid but slack
      end when the true floor is above 0. An infeasible LP contributes +∞.
      If both are infeasible, the end is unknown (−∞), as in Decision 10.
    - **Upper ends of basis coefficients** come from monotonicity and the
      pins alone. A support row never bounds a basis coefficient above,
      because θ0's factor κᵢ·fᵢ is positive.
    - **β and δ ranges** come from the relaxed rows only when every
      feasible point has θ0 ≤ 0, that is when max θ0 over monotonicity and
      the pins is ≤ 0. Otherwise they are unknown.
    - **γ_R's range** is `[δ_hi/a, δ_lo/a]` componentwise, and only when θ0
      is fixed at a < 0. A pin can fix θ0, or this LP can force it, after
      which the LP runs once more with θ0 pinned. At a = 0 the rows do not
      involve γ, and with θ0 free, δ/θ0 is unbounded, so γ_R's range is
      unknown in both cases.

    Decision 10's width rule then forces coefficients. A basis coefficient
    takes its right fixed neighbour, β the midpoint of its range, and γ_k
    `d_k/a`, with `d_k` the midpoint of δ_k's range. This replaces "γ is
    never forced": γ is forced only through this decision, and only with θ0
    fixed below 0. A scaled row whose coefficients are all fixed is a
    constant row, checked at the gate's normalised 1e-8 tolerance because a
    forced pin enters it (Decision 10's implementation record), and then
    dropped. Decision 11 uses these ends for profiles unchanged. A slack end
    lies beyond the true floor. The refit there fails, and the profile
    bisects inward from it (#262), so the worst case is today's `nan` and
    never a wrong endpoint. Every endpoint still comes from a verified refit.
    Fits with no scaled support rows have no δ column and are unchanged bit
    for bit.

    Witness: on the #240 scaled vertex (n = 1000, order 6, offset 0.2, two
    shift covariates and one scale covariate, all of both signs), the
    relaxed floor is exactly −0.2, the true floor, which Jensen's inequality
    reaches at β = 0, γ = 0 because 0 lies in the interior of the convex
    hull of the rows (x_d,i, x_s,i). With θ0 pinned at −0.2 the LP gives
    β = 0 and δ = 0 as single points, so β and γ are forced to 0. Before
    this decision θ0's profile was `nan` on both sides on every solver. The
    first lower bracket point, −0.2003, lay beyond the floor. The upper
    side's refit at −0.2 was `inconclusive`: its active Jacobian was rank
    deficient, with an MFCQ margin below 1e-3.

## Considered options

- **`NaN` rows and columns in `vcov`** (R's "not estimated"). Rejected: they
  poison `J V Jᵀ` in `confband` (`NaN·0 = NaN`), so every consumer would have to
  slice them out.
- **A free-only `vcov` shape, as in R.** Rejected: it breaks alignment with
  `theta_` for every consumer.
- **A degenerate `[c, c]` interval.** Rejected: it reads as an estimate known
  with certainty, and R reports `NA`.
- **`ValueError` for an explicit `parm` on a fixed index.** Rejected: R returns
  `NA` either way, and `parm=None` must not abort.
- **A squeezed coefficient left estimated, as R does** (Decision 9). R
  `mlt` 1.8.4 with only θ2 and θ4 fixed on the #245 witness returns
  θ̂3 = c − 1.4e-10, which is infeasible. Its logLik is 3.6e-6 above the
  constrained optimum, with df 3 and an SE of 4.8e-5 from the unconstrained
  Hessian. Its Wald interval for θ3 extends past c. Rejected: with θ2, θ3
  and θ4 written into `fixed=`, the same model has df 2, so R's df depends
  on how the pins are written, and no data can move θ3.
- **A gate rule that reads the opposing rows e_k, −e_k as one equality**
  (Decision 9). Rejected: special-case row algebra in the certificate for
  rows that are already known to be redundant.
- **A squeezed coefficient with interval [c, c].** Rejected for the reason
  given above for a degenerate interval.
- **Stopping the profile bracket an ε inside c.** Rejected: it is an
  approximation, and it leaves user fits with equal adjacent pins
  `inconclusive`.
- **`nan` with a warning at the support floor, or an open interval there**
  (Decision 11). Rejected: the floor is part of the model (ADR 0005), as a
  pin is, and the likelihood-ratio set is defined on the parameter space.
  Today's `nan` on θ1–θ3 comes from the bracket overshooting the floor, not
  from θ̂ being on it.
- **A closed-form floor for unconditional fits only** (Decision 10).
  Rejected: on a conditional fit, the bound on θ0 is
  min over β of max_i(−offset_i − x_i β), which needs an LP in general,
  and verified conditional vertex fits are where it bites (#247).
- **Forcing only inside profile refits** (Decision 10). Rejected: it leaves
  user fits pinned at the floor `inconclusive`, the same defect as #245.
- **Forcing basis coefficients only** (Decision 10). Rejected: a forced β is
  just as determined and leaves the refit just as empty.
- **A separate "forced coefficient" term.** Rejected: downstream it behaves
  exactly as a fixed coefficient.
- **A first-order seed χ²₁/(2λ_j) from the bound's multiplier** (Decision
  11). Rejected: it needs comparable multipliers from every solver. The
  fallback step with doublings reaches the same root within Brent's 1e-6.
- **No end from the scaled support rows** (Decision 12). Rejected: the
  floor is part of the model (ADR 0005) on scaled fits too, and the scaled
  vertex's θ0 stayed `nan` on both sides.
- **A closed-form floor** (Decision 12). With a constant offset c and 0 in
  the interior of the convex hull of the rows (x_d,i, x_s,i), the floor is
  −c. Rejected: it covers only those designs, which is why Decision 10
  rejected a closed form for the linear rows.
- **The exact convex programme** (Decision 12). For θ0 = −t < 0 the rows
  read `log t + 0.5·x_s,i·γ ≤ log(offsetᵢ + x_d,i·β)`, convex in
  (log t, γ, β). Rejected: it needs a nonlinear solver, whose approximate
  answer could put an end inside the feasible range, which is wrong, not
  merely incomplete, unless a dual certificate backs it. The relaxation is
  valid by construction and is exact on the witness.
- **Forcing β only, keeping "γ is never forced"** (Decision 12). Rejected:
  on the witness floor the rows `−0.2·fᵢ ≥ −0.2` leave only γ = 0, so the
  pinned refit stays degenerate.
- **No end for a floor above 0** (Decision 12). Rejected: the end 0 is
  valid, and clipping there gives the profile #262's inward bisection
  instead of an inner-fit failure at an overshooting doubling.
- **The relaxation when γ is fixed** (Decision 12). Rejected: the exact
  rows are linear there, so Decision 10's exact LP applies to θ0 of either
  sign.

## Consequences

- **Intentional differences from R.** A fixed coefficient's SE is 0 where R
  has no entry, and `vcov()` keeps the full shape. Intervals and df match R.
- **Pinned fits change.** Their SEs, Wald intervals, `confband`,
  `sandwich_vcov`, `wald_test`, AIC/BIC and profiles change. Fits without fixed
  coefficients are unchanged, and the `tram` classes set no pins.
- **Fits with equal adjacent fixed coefficients become verifiable.**
- **A violated constant row raises.** `optimize()` raises `ValueError`
  (`ConstantRowError`) before solver setup when the pins break a row they fix
  entirely, such as `lower` below the exponential support floor. R's
  `.mlt_setup` drops the row without checking it (#232). A profile refit
  pinned there is an inner-fit failure, as before.
- **Profile intervals near a fixed coefficient** can end exactly at c, a
  boundary where χ²₁ calibration is only nominal, as it already is for
  active monotonicity ties.
- **An all-fixed fit is evaluated, not optimised** (Decision 8). Its
  inference is defined by Decisions 2–4: a zero `vcov()`, `[nan, nan]`
  intervals and df 0. R's `vcov()` and `confint()` instead fail on the
  0 × 0 Hessian.
- **Squeezed coefficients are fixed** (Decision 9). On the #245 witness
  (`fixed_params={2: c, 4: c}`) every solver verifies θ3 = c exactly, with
  df 2 and AIC 406.664. The tests compare against R's written-out fit
  (`reference/squeezed_*`). R's own fit of the witness is an intentional
  difference: df 3, AIC 408.664, and a finite Wald interval for θ3.
- **Coefficients forced by support rows are fixed** (Decision 10). Pinned
  exponential fits whose pins force other coefficients onto the support
  floor become verifiable, with fewer degrees of freedom. Their reference
  is R's `mlt(fixed=)` with the forced coefficients written out. The pin set
  now depends on the data, which costs at most two LPs per coefficient on
  pinned fits with linear support rows.
- **Profiles end at the feasible range** (Decision 11). Profile intervals at
  the exponential support floor are finite on every solver, and they can
  end exactly at the floor, where χ²₁ calibration is only nominal, as at a
  fixed neighbour.
- **Scaled support rows bound the range** (Decision 12). On scaled
  exponential fits, θ0's profile ends at the floor where the relaxation is
  exact, and pinned fits on the floor force β and γ and become verifiable.
  Where the relaxation is slack, ends stay incomplete, never wrong. The pin
  set of scaled fits now depends on the data too. Each LP gains one column
  per free γ.

## Implementation record (2026-12-07, [#262](https://github.com/RMKruse/mltpy/issues/262))

Decisions 10 and 11 are implemented in `optimizer._linear_support_rows`,
`_feasible_ranges`, `_forced_coefficients` and `_parameter_pins`, and in
`_profile_bounds`, `_confint_profile` and `_profile_root` (the search, in
`mltpy._profile` since #324). Two cases the
decisions left open were settled with RMKruse in the implementation session:

- **A forced shift coefficient takes the range midpoint.** A basis
  coefficient's range ends above at its nearest fixed basis neighbour,
  because a support row has no non-zero on θ1, …, θ(p−1) and a positive one
  on θ0. So "the value of the pin that bounds it" is exact there. A β forced
  by support rows has no such pin: θ0 = 0 with rows `θ0 + β ≥ 1` and
  `θ0 − β ≥ −1` forces β = 1. It is pinned to `(lo + hi)/2` from the LP. A
  constant row with a non-zero on a forced pin is checked against the gate's
  normalised tolerance, `(aᵀθ − b)/max(1, |b|, ‖a‖₁) ≥ −1e-8`, through the
  builders' `forced=`. Rows constant under the user's pins keep Decision 7's
  exact check.
- **A failed refit at a range end bisects inward.** On the support-floor
  witness slsqp's ridge SE of 500 clips θ3's first lower bracket point to the
  end 0. Pinned there, θ3 forces every coefficient to 0, where h′ ≡ 0 and the
  likelihood is −∞, so the refit raises. Decision 11's rule then has no
  likelihood ratio to compare. The end is not an endpoint: the remaining
  bracket steps bisect between the last point with f ≤ 0 and the end until
  f > 0, and `brentq` runs on that bracket. A failure at a bisection point
  is an inner-fit failure. Every endpoint still comes from a verified
  refit. This applies at every range end, fixed neighbours included.
  *Extended on 2026-12-11 by ADR 0019, Decisions 5–9 (#286):* the search
  retreats in the same way from any failed bracket point, a failure at a
  bisection point moves the retreat further in, and a retreat that finds no
  f > 0 is an inner-fit failure, never `±inf`.

The rounding rule of Decision 11 applies at every end, fixed neighbours
included. It turns a `ValueError` that escaped `confint()` on a normal fit,
where slsqp left θ̂1 one ulp past its fixed neighbour, into the interval the
other solvers give. The "further out" inner-fit failure applies only to
LP ranges; a fixed-neighbour end keeps Decision 6's behaviour.

Evidence (`research/forced-coefficients/`): R's written-out `mlt(fixed=)`
fit matches on all three solvers (`reference/forced_coef_*`); every witness
interval is finite; 24 seeded fits without linear support rows or without
pins replay bit for bit; no test-checker verdict and no pre-existing
test's library verdict moves; the forced-set LPs cost 0.20 s at n = 10⁴
and 2.15 s at 10⁵ per derivation.

## Implementation record (2026-12-08, [#272](https://github.com/RMKruse/mltpy/issues/272))

Decision 12 is implemented in `optimizer._range_rows` (`_rows._range_rows`
since #296), which returns the
linear rows or, for the nonlinear block, a `_ScaledRows` (monotonicity
plus the `ScaledSupportConstraint`), and in `_scaled_ranges` and
`_forced_coefficients`. `_feasible_ranges` dispatches on the row type, so
the linear path makes the same LP calls as before. `_forced_coefficients`
runs a second pass when the first forces θ0. Profiles reach the ends
through `ConditionalTransformationModel._support_range_rows`, unchanged
otherwise. Three cases were settled with RMKruse in the implementation
session:

- **auglag boxes pinned θ0, β and γ in the scaled increment solve.** That
  solve held a pin on θ0, β or γ only through its PHR equality row. With
  θ0, β and γ all pinned, every scaled support row is constant and dropped.
  γ was then held by a penalty alone, along which the likelihood grows
  exponentially, so the subproblem was unbounded. auglag raised "no
  usable candidate", on the base tree too, for the same pins written out by
  hand. Each pinned identity coordinate of the increment solve (θ0, β, γ)
  is now boxed at its value. Its equality row stays, and the bound
  multiplier `ν_lo − ν_up` is folded into that row's `λ_eq`, so the
  reported multipliers still satisfy stationarity. Pinned basis
  coefficients above θ0 are increments, not coordinates, and keep the PHR
  row only. Scaled auglag fits with a β or γ pin move, the scaled no-shift
  fits included, since they use the same solve. The four such suite fits
  stay verified and keep passing their assertions.
- **SLSQP's θ is compared with R at rtol 1e-5.** On the forced fit SLSQP's
  top coefficient θ6 differs from R's by 1.4e-6 relative, along a flat
  direction. Its ℓ agrees to 4e-14 relative. ℓ, df and AIC are checked at
  1e-6 on every solver, and θ at 1e-6 on auglag and trust-constr.
- **A scaled constant row with a forced pin is checked at the gate's
  tolerance.** A forced β or γ is a midpoint, so the row it makes constant
  can sit just below 0. Such a row (one with a non-zero Jacobian entry on a
  forced coordinate) is checked at
  `g/max(1, |offsetᵢ|, ‖∇g‖₁) ≥ −1e-8`, as Decision 10 checks linear rows.
  Every other constant row stays exact.

R's `mlt` stops this design about 6e-6 short in ℓ, and its θ is off by
3e-5. `reference/generate_reference.R` therefore polishes its fit by
active-set Newton steps, checks KKT and the gain in ℓ, then writes
`reference/forced_scaled_coef_*`.

Evidence (`research/scaled-support-range/`):

- On the scaled vertex θ0's interval is [−0.2, −0.198059006387] on all
  three solvers, with the upper ends agreeing to 4e-13. The oracle's
  likelihood ratio at a verified refit pinned there is χ²₁ to brentq's
  `xtol`. Every other interval equals #266's to 3e-16. No side moved, and
  no warning was raised.
- `fixed_params={0: -0.2}` forces β = γ = 0 and verifies on every solver.
  Its ℓ matches R's to 4e-14 relative, with df 6.
- The slack-floor witness ends at its relaxed floor 1.6e-4 below the true
  one. The profile bisects inward and gives `nan` there, never an end past
  the true floor. The positive-floor witness gets the end 0.
- The relaxed floor never lies above the convex programme's floor or above
  θ0 at sampled feasible points (12 seeded designs).
- 39 fits replay bit for bit: #262's 24, plus 15 unpinned scaled fits
  (shift, shift and offset, offset only, right-censored, and the vertex).
  Outside the new tests, the suite's library verdicts move only on those
  four pinned scaled auglag fits, the auglag vertex profile and the
  rewritten #266 θ0 test. All of them stay verified, and the test-side
  strict and acceptance verdicts move nowhere.
- The forced-set LPs cost 0.11 s at n = 10⁴ and 1.06 s at 10⁵ with a θ6
  pin. With a θ0 pin, which also runs β, δ and γ, they cost 0.17 s and
  1.67 s, inside twice #262's figures.
