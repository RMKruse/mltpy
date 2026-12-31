# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.0] — 2026-12-31

This release also contains the changes first published with the `v0.5.0` tag
(2026-10-31). That tag kept the version strings of 0.4.0 and had no section of
its own here; its entries are merged into the sections below.

### Optimizer correctness

This section records every intentional change of status, value and error from
the optimizer audit (#168, #176). Entries are newest first. Where an older entry
describes an interim state, a later one has replaced it, and the older one
points to it. The main changes for existing code are:

- **Status.** `converged=True` now means that the returned point passed an
  independent first-order check. Backend success alone no longer counts, so
  fits can move in either direction. The backend's own verdict is in
  `raw_success`, `raw_status` and `solver_message`, the check's in
  `verification`. (#203, #247, #279)
- **Values.** The likelihood is evaluated without the ±30 clip and with
  accurate tails. Truncated fits run a five-start search and may return a
  different, better θ. Every solver minimises the mean negative
  log-likelihood, with new default tolerances. Interaction standard errors use
  the closed-form Hessian, and singular Hessians get R's ridge.
  (#193, #194, #201, #209, #118, #241)
- **Errors.** `fit()` raises `RuntimeError` when no attempt is usable, and
  `vcov()` and its consumers raise where R's `vcov.mlt` refuses. Inputs that
  were silently ignored or failed late now raise before fitting: empty input,
  invalid weights, conflicting pins, censored rows that contradict the declared
  censoring, zero-width censored intervals, truncation with scaling or
  interaction, and `lower` / `upper` on interaction fits. (#206, #253, #250,
  #199, #196, #197, #244)
- **Warnings.** Inference on an unverified fit emits a `ConvergenceWarning`,
  standard errors of Laplace fits with exact rows a `UserWarning`, and a search
  that finds several distinct verified objectives a
  `CompetingSolutionsWarning`. (#229, #278, #209)
- **Intervals.** Coefficients fixed by pins get zero standard errors and
  `[nan, nan]` intervals and do not count towards AIC and BIC. A profile
  interval side without a trustworthy endpoint is `nan`, or raises for an
  explicit `parm`. (#231, #207, #280, #286)

Intentional differences from R are listed in
`docs/dev/implementation-notes.md`, "Intentional differences from R".

- **The profile search retreats from a failed bracket point** (ADR 0019,
  Decisions 5–9). The search starts at `θ̂_j ± 3·se_j`. Where the standard
  error is large against the profile, as on interval-censored fits with an
  extreme-value base, the pinned refit fails there, and `confint(type="profile")`
  gave the side up although its endpoint exists. It now bisects between the
  failed point and the last one below the critical value.
  - **Sides that were `nan`, or raised for an explicit `parm`, are now mostly
    finite**: 1,468 of 1,647 on 410 designs and three solvers. An endpoint is
    returned only where every failed refit lies beyond it, and without a
    warning.
  - A retreat that finds no crossing is an inner-fit failure: `nan` with a
    `ConvergenceWarning`, or `RuntimeError` for an explicit `parm`. This is
    typical of truncated fits whose likelihood ratio levels off below the
    critical value. After a failed refit at the end of the feasible range such
    a side **was `±inf` and is now `nan`** (9 sides on the same designs). `±inf` remains for a search in
    which no refit failed.
  - Every endpoint that was finite is bit-identical. A failure at `θ̂_j` or
    inside the root search, a jump, and "better solution found" behave as
    before.
  - Calls with failed bracket points take longer: refit time rises by 39 %
    and 17 % on the two groups of designs with auglag, and two to three times
    on a flat side. A refit that cannot succeed is expensive on auglag, up to
    350 s for one pin, because every failure retry runs its full budget.
    `max_restarts` bounds the retries. (#286)

- **An undefined Hessian at a trust-constr iterate no longer aborts a fit or a
  profile interval.** With `solver="trust-constr"`, `confint(type="profile")`
  could raise a bare `InfeasibleParameterError: hessian() produced non-finite
  entries`, and with `parm=None` it lost every interval. An iterate may break
  the monotonicity constraints, and the likelihood has no Hessian there.
  `fit()` could raise it too, on interaction models in particular, for example
  with one large outlier, a scale term and `search_budget=4`. It now counts as
  a failed attempt, so the other starts and the failure retries run. Only if no
  attempt survives does `fit()` raise `RuntimeError`, and the interval side is
  an inner-fit failure (`nan` with a `ConvergenceWarning`, or `RuntimeError`
  for an explicit `parm`). Argument errors still raise `ValueError`, and fits
  and intervals that completed before do not change. (#284)

- **Interval log-probabilities are right on extreme extreme-value intervals.**
  With `base_distribution="min_extreme_value"` or `"max_extreme_value"`, trial
  points beyond a log-probability of −1e6 are recomputed in 50-digit
  arithmetic, which failed in two ways:
  - Intervals wider than about 2.3e6 on the `h` scale raised a bare
    `decimal.Overflow`. It left `confint(type="profile")`, and with
    `parm=None` it lost every interval.
  - Intervals far in the light tail, where the probability itself is below
    `exp(-1e6)`, returned `-inf` instead of the finite log-probability, so
    the likelihood called a feasible point infeasible.

  Both now return the correct value. Every value that was finite before is
  bit-identical. A pinned refit that fails for another reason, such as no
  feasible solution far from the estimate, stays an inner-fit failure. (#283)

- **An overflow inside SciPy no longer aborts a fit or a profile interval.**
  With `solver="trust-constr"`, `confint(type="profile")` could raise a bare
  `ValueError: array must not contain infs or NaNs`, and with `parm=None` it
  lost every interval. The likelihood was finite throughout: trust-constr's own
  arithmetic overflowed on a far excursion. `fit()` with `fixed_params` could
  raise it too. It now counts as a failed attempt on every SciPy path, and the
  failure retries run. Only if no attempt survives does `fit()` raise
  `RuntimeError`, and the interval side is an inner-fit failure (`nan` with a
  `ConvergenceWarning`, or `RuntimeError` for an explicit `parm`). Argument
  errors still raise `ValueError`, and fits and intervals that completed before
  do not change. (#282)

- **Profile intervals no longer fail or end at a jump between two maxima**
  (ADR 0019; ADR 0012, Decision 10). This concerns fits whose likelihood has
  several local maxima, in practice truncated fits.
  - `confint(type="profile")` with `solver="trust-constr"` could raise a bare
    `ValueError: f(a) and f(b) must have different signs`, or return an
    endpoint on top of the estimate. A refit pinned at the fitted value left
    the fitted maximum, because SciPy starts every slack at 1 or more. The
    refit's warm start now competes with trust-constr's point. On four
    truncated designs this completes 9 interval sides and moves 14. A search
    with more starts completes on 13 of those: 12 move closer to its endpoint,
    and one moves 9.4e-4 away, inside a jump too small to detect.
  - A refit at the fitted value that still falls short of the fitted
    log-likelihood is an inner-fit failure.
  - On every solver, auglag included, the root search could end at a jump of
    the profile, where refits on the two sides reach different maxima. The
    endpoint was too close to the estimate, once 0.54 instead of 2.64. Such a
    side is now an inner-fit failure: `nan` with a `ConvergenceWarning` for
    `parm=None`, `RuntimeError` for an explicit `parm`. **Intervals that were
    finite can therefore become `nan`**: 4 of 54 sides on auglag, 7 of 56 on
    SLSQP and 8 of 44 on trust-constr.
  - Jumps of at most 0.1 in the likelihood ratio, and jumps before the
    endpoint, are not detected. Their endpoints are too close to the
    estimate: by at most 4.6 % of the half-width on these designs, but by up
    to 7.7 % (auglag), 26 % (SLSQP) and 2.2 half-widths (trust-constr) on
    small, heavily truncated samples. Intervals on truncated fits are local.
    Starting refits from the nearest solved one as well was measured and
    rejected. (#281)

  Profiles of untruncated fits do not change. (#280)

- **Laplace fits on a kink are verified by a kink certificate** (ADR 0018).
  A Laplace fit with a positive-weight exact row usually has its best point
  on the kink `h = 0`, where the smooth first-order gate does not apply, so
  it was reported unconverged however good it was. The library now checks
  such a point against the nonsmooth first-order conditions, with each kink
  row's weight in `[−1, 1]`. Intentional changes on these fits:
  - A point that passes is `verified`, with `converged=True` and no
    `ConvergenceWarning`. `verification["certificate"]` is `"kink"`, and each
    threshold records `kink_rows` and `kink_weights`.
  - A point that fails at every threshold is `rejected`. It was
    `inconclusive`, with a reason starting `unverified: Laplace exact-row
    kink`, which no longer occurs.
  - A verified kink point competes by its likelihood. A fit can no longer
    return a smooth verified point above a lower certified kink point that
    its own search found, as 40 of 354 holdout fits did.
  - Failure retries no longer run once a kink point is verified. Most such
    fits are faster (median time ratio 0.27–0.89 by solver and design type).
    A few truncated fits return a lower likelihood, because a retry used to
    find a better vertex: 6 of 354, by at most 8.1e-3 per unit weight.
    `search_budget` searches more widely.
  - `CompetingSolutionsWarning` now fires on many truncated kink fits (96 of
    210 on the holdout).
  - Profile `confint()` gives finite intervals on most of these fits, where
    every side was `nan` (15 of 16 designs on auglag, 12 of 16 on
    trust-constr). On a truncated fit that is not the best point of its
    likelihood it can now raise "better solution found" instead.

  On a fresh pre-registered holdout (118 designs × 3 solvers), verified
  returns go from 42 to 336, and the independent test checker accepts every
  one. Standard errors on these fits stay invalid, verified or not, and
  `vcov()` still warns. Every other fit is unchanged bit for bit. (#279)

- **`vcov()` warns on Laplace fits with exact rows** (ADR 0014, Decision
  13). On an exact row the Laplace `−log f(h) = log 2 + |h|` has no
  curvature, so the Hessian omits those terms and the standard errors are
  not valid, even where the matrix is regular and the numbers look
  plausible. On such a fit, with at least one positive-weight exact row,
  `vcov()`, `standard_errors()`, Wald `confint()`, `sandwich_vcov()`,
  `sandwich_se()`, `wald_test()` and `confband()` now each emit one
  `UserWarning` per call, whether or not the fit is verified. It points to
  `confint(type="profile")`, which does not emit it. It comes in addition
  to the unverified-fit warning, R's ridge warning and the refusal. No
  returned value changes, so the numbers stay R's. Censored-only Laplace
  fits, fits whose exact rows all have zero weight, and every other base
  distribution do not warn. (#278)

- **Laplace kink fits are polished onto the kink** (ADR 0008, amendment of
  2026-12-08). On a Laplace fit with a positive-weight exact row, every
  usable attempt of every solver is polished with kink rows held at
  `h = 0`. These are the movable, positive-weight exact rows: the
  `|h|` kinks where most such fits stop short. On SLSQP and trust-constr
  the polish runs after the SLSQP refinement. The polish works on the
  smooth part of the likelihood, and each kink row's multiplier is boxed
  by its weight. A converged polish competes with the attempt's point under
  the restart ranking. Where the plain polish would not run, it is offered
  only if it holds a kink row. On a fresh pre-registered holdout (118
  designs × 3 solvers), returns more than 1e-9 above the best fall from 98
  to 7 on auglag, 24 to 12 on SLSQP and 88 to 48 on trust-constr. No
  returned value rises, and no `verified` verdict moves. On the exact
  cells, every return that lay more than 1e-9 above mlt 1.8.4 now lies at
  or below it, except one trust-constr fit in another basin, unchanged.
  The worst median cost ratio is 1.30. Returned values change on these
  fits. On the convex LAD test design, every solver now returns the exact
  MLE, an LP vertex. Returned points that the test checker's kink
  certificate accepts rise from 15 to 105 on auglag, 74 to 103 on SLSQP
  and 20 to 70 on trust-constr. The library verifies such points since
  #279 (above). Censored-only Laplace fits and every other fit are
  unchanged bit for bit (the test suite, #180's 302 shift designs and #255's
  192 interaction configurations). (#274)

- **Scaled exponential support rows bound the feasible range and force β
  and γ** (ADR 0010, Decision 12). The support rows of a scaled
  exponential fit with a shift block or an offset,
  `θ0·exp(0.5·x_s·γ) + x_d·β ≥ −offset`, are nonlinear, so they gave no
  feasible-range end and forced no coefficient. For θ0 ≤ 0, `e^u ≥ 1 + u`
  turns them into linear rows in (θ0, β, θ0·γ), whose LP ranges enclose
  the true ones; with every γ fixed the rows are exactly linear. On the
  #240 scaled vertex (n = 1000, order 6, offset 0.2) θ0's profile interval,
  `nan` on both sides on every solver before, is now [−0.2, −0.1980590]
  on all three, agreeing to 4e-13, with the likelihood ratio χ²₁ at its
  upper end; every other interval is unchanged. `fixed_params={0: -0.2}`
  there forces β = 0 and γ = 0, and the fit, `inconclusive` on every
  solver before, is verified and matches R's `mlt(fixed=)` fit. Where the
  relaxation is slack, a range end lies beyond the true floor, and a
  profile there bisects inward or gives `nan`, never a wrong endpoint.
  auglag's scaled increment-coordinate solve now boxes every pinned θ0, β
  and γ at its value: with all three pinned the support rows are constant
  and dropped, γ was held only by a penalty row along which the
  likelihood grows exponentially, and auglag raised "no usable candidate".
  A row that only a forced pin makes constant, scaled ones included, is
  checked at the gate's normalised tolerance 1e-8. Fits without scaled
  support rows, and scaled fits without pins, are unchanged bit for bit.
  (#272)

- **Laplace points near the kink are unverified, not rejected** (ADR 0017,
  Decision 6). A feasible point whose smooth first-order gates fail at every
  activity threshold, with a movable, positive-weight exact Laplace row at
  `|h| ≤ 1e-6`, is now reported with verdict `inconclusive` and a reason
  starting `unverified: Laplace exact-row kink;`, where it was `rejected`.
  The library's own kink certificate (#279, above) has since replaced this
  label.
  The smooth gate's failure there does not show that the point fails the
  nonsmooth first-order conditions. No other verdict moves, `converged` and
  the restart ranking are unchanged, and the fitted points are bit for bit
  the same. The test suite gains a *kink certificate*, a Clarke-stationarity
  check at Laplace kink points, validated on a pre-registered 118-design
  holdout (`research/kink-certificate/`). (#271)

- **Profile intervals where `vcov()` is refused or ridge-regularised**
  (ADR 0014, Decisions 11–12). Profile `confint()` seeded its bracket with
  `θ̂_j ± 3·se_j` from `vcov()`, so it inherited the refusal: on the scaled
  exponential vertex (n = 1000, order 6, offset 0.2), which all three
  solvers verify, it raised before any refit. Where `vcov()` returned R's
  ridge, the "SE" was the regulariser's scale (378 and 1000 on the unscaled
  vertex), and the profile repeated R's ridge warning. A profile interval
  is the likelihood-ratio set and needs no covariance, so it is now
  computed there, seeded with `1e-4·max(1, |θ̂_j|)` on both sides (ADR
  0010 Decision 11's zero-SE seed), without the ridge warning. On the
  scaled vertex θ₁–θ₆, both β and γ get finite intervals on every solver,
  agreeing to 1.8e-9; θ₀ stayed an inner-fit failure until the scaled support
  rows gave it a feasible-range end (#272, above). On the unscaled vertex
  the intervals move by at most 2.6e-7, within brentq's `xtol` of 1e-6.
  Standard errors, Wald `confint()`, the sandwich, `wald_test()` and
  `confband()` keep refusing, and every fit whose `vcov()` is `inv(H)` or
  the active-set form keeps its profile intervals bit for bit. At such
  points the χ²₁ calibration is nominal. This differs from
  `tram::profile.tram`, which stops where `vcov.mlt` does. (#266)

- **trust-constr fits without support rows are polished where the SLSQP
  refinement does not run** (ADR 0012, Decision 6). On fits without
  exponential support rows, an attempt that the refinement skips now gets the
  active-set polish inside the attempt: a raw failure such as `maxiter`, no
  `max_iter` budget left, or more than 1000 constraint rows. It competes under
  the usual candidate rule, and an attempt the refinement does refine is
  unchanged.
  - **Intentional status and value changes.** A fit that stopped at its
    iteration limit can now be verified, at a higher log-likelihood.
    `raw_success` keeps the failure. The witness is an interaction fit whose
    attempts all end on `maxiter`: it was `rejected` and now verifies at
    auglag's log-likelihood.
  - On 302 shift designs and 192 interaction configurations every other fit is
    bit-identical. SLSQP attempts that the refinement skips stay unpolished
    (Decision 8), Laplace fits with exact rows excepted (#274, above). (#263)

- **Coefficients the pins force onto the support floor are fixed** (ADR
  0010, Decision 10). On an exponential fit with linear support rows and at
  least one pin, a basis or shift coefficient whose feasible range (two
  HiGHS LPs over monotonicity, the support rows and the pins) is at most
  `1e-8·max(1, |c|)` wide is a fixed coefficient, pinned to `c` on every
  solver: its right fixed neighbour's value for a basis coefficient, the
  range's midpoint for β. γ is forced only on scaled support rows (#272,
  above). `fixed_params={1: 0.0}` on an
  unconditional exponential fit forces θ0 = 0; `lower=0.0` with covariates
  of both signs and no offset forces β = 0. These fits were `inconclusive`
  on every solver (no interior, so MFCQ fails); they now verify, with
  fewer degrees of freedom, and match R's `mlt(fixed=)` with the forced
  coefficients written out (ℓ −69.3967, df 2). A row only a forced pin
  makes constant is checked at the gate's tolerance 1e-8, not exactly.
  The pin set now depends on the data. Fits without exponential support rows,
  or without a pin, run no LP and are unchanged bit for bit. The LP costs
  0.2 s at n = 10⁴ and 2.2 s at 10⁵ per derivation, which a pinned fit
  runs twice. (#262)

- **Profile intervals end at the feasible range** (ADR 0010, Decision 11).
  On fits with linear exponential support rows the profile bracket of each
  coefficient stops at the ends of its feasible range, including the
  support floor of θ0 and every basis coefficient above it; an end is the
  endpoint when the likelihood ratio there is below χ²₁. On the n = 40
  support-floor witness `confint(type="profile")` returned `nan` with a
  warning on every lower side on slsqp and trust-constr (the ridge SE of
  500 overshot the floor), and raised on auglag (θ0's SE is exactly 0).
  Every interval is now finite on all three solvers, and θ0's is
  `[0, χ²₁/(2W)]`. θ̂_j past an end by at most `1e-8·max(1, |c|)` starts the
  search from the end (this also fixes a `ValueError` escaping `confint()`
  when slsqp left θ̂_j one ulp past a fixed neighbour); further out, that
  side is an inner-fit failure. A zero SE on an end seeds the far side with
  `1e-4·max(1, |θ̂_j|)`. A failed refit at an end, as where the pins force
  every coefficient onto a point with no finite likelihood, makes the
  search bisect inward instead of returning `nan`. R gives no reference.
  (#262)

- **Interaction trust-constr fits use the closed-form Hessian** (ADR 0012,
  Decision 5). On an `InteractionBasis` without exponential support rows,
  `solver="trust-constr"` now receives the analytical Hessian and the fixed
  barrier of 1e-6 instead of SciPy's BFGS approximation. This is an intentional
  value change at the stopping tolerance: on 160 configurations it matches BFGS
  on every verdict but one, which it wins, agrees in the verified mean
  log-likelihood to 1.4e-10, and runs 1.9–3.5 times as fast. Laplace fits, fits
  with exponential support rows and attempts whose start has an undefined
  likelihood keep BFGS. (#256)

- **Standard errors on `InteractionBasis` fits use the closed-form observed
  information** (ADR 0003, #127 amendment). `hessian()` and `hessian_`, and so
  `vcov()`, every inference method built on it and the active-set polish, took a
  finite-difference Hessian that failed the independent check, in the `Θγ` and
  `γγ` blocks of scaled models too. It is now exact for every base distribution
  the path accepts.
  - **Standard errors change**, by up to 1.5 % on the fits measured. Where the
    finite difference was indefinite, the information can now be positive
    definite.
  - At R's θ, `hessian()` and its inverse match R's `Hessian()` and `vcov()` to
    `rtol=1e-6` on unscaled models. On scaled models R's Hessian is not a valid
    reference, so the test suite checks against its independent oracle instead.
  - On a Laplace exact row at `h = 0` the Hessian takes `ψ' = 0`, as on the shift
    path, where R takes −1.
  - A non-positive `∂h/∂y` on a positive-weight row raises
    `InfeasibleParameterError`. (#118, #127)

- **`vcov()` refuses where R's `vcov.mlt` refuses, and every consumer
  inherits it** (ADR 0014, Decision 8). `vcov()` returned a matrix with a
  negative diagonal entry, and only `standard_errors()` (with Wald
  `confint()` and the profile seed) refused it. At the two verified points
  where R stops with "Hessian is not invertible" (the shallow truncated
  point, the scaled exponential vertex), `sandwich_vcov()`, `sandwich_se()`
  and the sandwich Wald test returned finite values, the information Wald
  test returned W < 0 with p = 1 (−65.6, −1411), and `confband()` returned
  zero-width bands. `vcov()` now raises `RuntimeError` in every
  `regularize` mode when any diagonal entry of the returned matrix is
  strictly negative, with no tolerance; `sandwich_vcov()`, `sandwich_se()`,
  `wald_test()` of both types and `confband()` raise with it, with the
  existing verified and unverified messages. `confband()` no longer clips
  `Var(η)` at 0. Every matrix `vcov()` returns is unchanged, and none of the
  160 unconditional exponential fits of the #252 corpus is refused. A
  matrix with a negative diagonal is still reachable as `hessian_`. (#253)

- **The bordered active-set covariance cannot round a zero variance
  negative** (ADR 0014, #252 amendment). Where `vcov()` uses the bordered
  form, a coordinate held by its active rows (θ₀ under the exponential
  support row) has variance exactly 0. `inv(K)[:n, :n]` returned it as
  rounding noise, negative (down to −4.0e-17) on 29 of 160 unconditional
  exponential fits. The block is now evaluated as `Z (ZᵀHZ)⁻¹ Zᵀ` in
  factored form `F Fᵀ`, whose diagonal is a sum of squares; it is the same
  matrix (6.7e-15 relative on those fits). An indefinite reduced Hessian
  keeps `inv(K)[:n, :n]` bitwise. Which form applies is unchanged, in
  `"active"` and `"auglag"`. (#254)

- **Empty input raises `ValueError`.** `optimize()` with zero observations
  raised `ZeroDivisionError` from the solver weights `1/n` on every solver,
  shift and `InteractionBasis` alike. With every coefficient pinned it
  returned a "fit" of zero rows. `fit()` already rejected an empty array but
  let an empty `CensoredData` through, so censored tram fits and `Polr` with
  explicit `levels` reached the same division. Both layers now run one check
  first, before weights, offset, scaling or any solver setup: "y must contain
  at least one observation (expected n ≥ 1), got n = 0." (#250)

- **The negative-diagonal refusal on a verified fit cites R** (ADR 0014
  amendment). `standard_errors()`, Wald `confint()` and the profile bracket
  seed raised "…may not be identified or the optimisation may have stalled at
  a saddle point" whenever `vcov()` had a negative diagonal entry, even at a
  verified constrained optimum. On a verified fit the `RuntimeError` now gives
  the minimum diagonal entry and `regularize`, says that `theta_` is held by
  its active constraints rather than by curvature, and that R
  `mlt::vcov.mlt` refuses such a Hessian too ("Hessian is not invertible").
  A verified fit with no active constraint keeps the saddle-point caveat.
  Unverified fits keep the old text. `sandwich_se()`'s message gains the
  same verified/unverified split. The `regularize="auglag"` docstring no
  longer claims to mirror R `vcov.mlt`, which has no constrained branch; the
  scaled-baseline Coxph match is stated as empirical. No returned covariance
  changes. New R fixture `trunc_vcov_*` for the truncated witness of #240:
  all three solvers verify R's basin, and `vcov()` at R's θ̂ is R's
  `vcov()`. At the shallow verified point R refuses the Hessian too. (#249)

- **auglag falls back to trust-constr on walled exponential fits** (ADR 0016).
  An exponential fit with interval-censored or left-censored rows can stall
  auglag at its start: at high Bernstein order the interval likelihood is
  `−inf` (R's `pexp`) only about 1e-4 (in `h`) past the support rows, and the
  first trial of auglag's inner L-BFGS-B lands there. On 24 of the 432
  designs of #211's grid (orders 10 and 20), auglag returned `converged=False`
  up to 1.12 mean NLL above the MLE. When such a fit's auglag search yields no
  verified candidate, or no usable one, `optimize()` now runs the fit
  `solver="trust-constr"` would run with the same config, and the better point
  under the restart ranking is returned. All 24 designs are now verified at
  trust-constr's point (bit for bit, under an integer seed), in at most 9.1 s.
  The other 408 designs, and every fit in the test suite, never run the
  fallback; their results are unchanged. New fields:
  `OptimizerConfig.solver_fallback` (default `True`; `False` measures auglag
  alone), `OptimizationResult.solver` (the solver of the returned point,
  `None` when every coefficient is fixed) and
  `OptimizationResult.fallback_search` (trust-constr's search records). The
  message names both solvers; no new warning. Profile refits follow the same
  rule. (#248)

- **auglag fits are polished on their active set** (ADR 0008). The old polish
  ran trust-ncg only on interior fits and stopped at SciPy's `gtol = 1e-4`.
  Every auglag fit is now polished by null-space Newton on its active rows: the
  equality rows (`lower` / `upper`, `fixed_params`, profile pins) and the
  inequality rows within `1e-6` of their boundary. Nonlinear scaled support
  rows contribute curvature to the Lagrangian Hessian. The polish stops when
  its next Newton step is negligible, never on a gradient tolerance, and
  releases or adds rows on their multiplier signs and a ratio test. Only a
  converged polish is offered. It competes under the restart ranking: within a
  verification class its NLL may exceed auglag's by the first-order cost of
  putting auglag's active rows exactly on their boundaries, plus `1e-12` nats
  per unit weight. Accepted points report diagnostics with the polish's
  multipliers in force. `polish=False` disables it; SLSQP and trust-constr are
  unchanged.
  - **R parity no longer depends on the start.** Every start-sensitivity case
    matches R from all 11 starts (worst ratio 0.035, previously up to 2.2).
    The β-pinned exponential shift/scale fit is back at `rtol = 1e-6` on θ.
  - **Pins hold exactly**, instead of to auglag's feasibility tolerance.
  - **Intentional status and value changes.** θ can move by up to about 1e-5
    along flat directions; the log-likelihood changes by no more than the
    feasibility price. Fits auglag left unverified can become verified: the
    default scaled Coxph fit goes from stationarity 2.4e-2 (rejected) to
    7e-17, matching SLSQP and trust-constr. An auglag run whose inner solver
    failed can be verified after the polish; `raw_success` and the message
    keep the failure.
  - **What stays unverified.** On the truncated witness, auglag's only usable
    start lies in a valley with reduced curvature 8e-12, where a gradient
    test would pass. The polish never settles there and offers nothing, so
    the fit stays unverified. A working set whose rows cannot all be tight is
    left unpolished.
  - **Cost.** Over the suite's 2,387 auglag fits the polish costs 2.3 s in
    total (median 0.6 ms). An exponential fit with 10,000 working support rows
    costs 9 ms.
  - The analytical shift Hessian inside a fit no longer re-resolves the base
    distribution (`_hessian_from_dist`). (#177)

- **auglag polishes each attempt before the restart stop test** (ADR 0008,
  amended). The active-set polish ran once, after restart selection, so the
  restart loop judged auglag's raw points: an attempt that only the polish
  would verify counted as unverified and ran every failure retry. It now runs
  inside each attempt, as the SLSQP refinement does, on every auglag route.
  Each attempt's candidate is its raw point or its accepted polish. The stop
  test, the restart ranking, `CompetingSolutionsWarning` and
  `OptimizationResult.search` judge that candidate, so the search records
  now hold post-polish objectives. `raw_success` and the message still
  report the selected attempt's raw auglag status. A raw point whose
  likelihood cannot be evaluated ranks as unusable, so a usable polish
  replaces it.
  - **Fewer retries, same points.** The default scaled Coxph fit is verified
    at attempt 1 instead of after all three retries, at an unchanged θ and
    log-likelihood. Across the suite, failure retries fall from 259 to 236.
    No fit gets a worse gate class or newly raises. Changed selected points
    move by at most 2.3e-9, apart from the ADR 0007 witness.
  - **Intentional status changes.** On the truncated witness, auglag at
    K = 1 no longer raises "no finite, feasible candidate", and the K = 5
    default no longer returns an unverified point with |θ| ≈ 309. Both verify
    the shallow basin that SLSQP verifies from the package start. A
    truncated shift design that raised now verifies SLSQP's point.
  - **Cost.** Every attempt is polished: 380 more polishes over the suite
    (0.7 s). Fits that verify without retries run up to 33% faster. Fits
    whose attempts all stay unverified still run every retry and now polish
    each, up to 21% slower on the ADR 0007 cost designs. (#228)

- **trust-constr's initial barrier no longer follows `tol`; support-row fits
  are polished on their active set** (ADR 0012, amended).
  - **Barrier.** Every trust-constr attempt with the exact objective Hessian
    now starts at `initial_barrier_parameter = 1e-6` on `F`, whatever `tol`.
    It was `tol`, which fell to 1e-12 with the mean-weight fixes, and with a
    negligible barrier an attempt from a strictly feasible start could end
    outside the support with status 4. BFGS attempts (exponential interval
    censoring, interaction, an undefined start NLL) keep SciPy's default.
    Interaction fits without support rows have since moved to the exact
    Hessian (#256, above).
    This is an intentional value change: an exact-Hessian fit can stop at a
    slightly different point, and an explicit `tol` no longer moves the
    barrier.
  - **Polish.** trust-constr fits with observation-wise exponential support
    rows (a covariate shift block, scaled support rows, or an interaction
    basis) now get auglag's active-set polish inside each attempt whose point
    is finite and feasible, whatever its raw status. Only a converged polish
    is offered, and it competes under the same rule and allowance as on
    auglag. When it offers no accepted candidate, the SLSQP refinement runs
    as before (raw success, at most 1000 rows). Accepted polishes keep the
    raw status, and their message names both stages; the polished θ can move
    at the gradient tolerance (by at most 1.4e-6 on the frozen interaction
    cells). Every other SciPy fit was unchanged here; trust-constr fits without
    support rows got the polish in #263 (above).
  - **Effect.** On the 36 frozen n = 10,000 support-row cells, trust-constr
    returns an accepted point on all 36, where it did on 22 (3 raised). The
    all-active exponential designs of #238, which raised "no finite,
    feasible candidate" on up to 8 of 8 seeds, now fit from one attempt at
    auglag's log-likelihood. Of 96 small exponential interaction designs,
    single attempts are accepted on 91 instead of 76, and all 96 with
    retries instead of 87. The library reported these all-active fits
    `inconclusive` on rank until it adopted MFCQ in the gate (#247, below).
    (#238)

- **Truncated fits with exact responses start from R's data-driven start**
  (ADR 0013). This is an intentional default change with no deprecation
  period, for ADR 0007's reason. When some positive-weight row has a finite
  truncation bound and every positive-weight response is exact, the package
  start is now R's `mlt:::.mlt_start`: a least-squares fit of `[B(y) | X]` to
  the base quantiles of the weighted empirical CDF minus the offset, under
  the monotone rows tightened by `√eps` and with a `1e-8` ridge. It is solved
  exactly as bounded least squares (equal to R's start to 1.8e-10 on all
  seven links), then pinned and projected onto every constraint, exponential
  support rows included. If no response has a finite quantile or the
  projection is infeasible, the linear start is used. The default search
  runs the data-driven start, then the linear start, then three
  perturbations of the data-driven start (radii 0.1, 0.1, 1). Failure
  retries perturb the data-driven start, and verification stays anchored at
  the linear start. Censored truncated fits, untruncated fits and every
  other path keep the linear start, and replay bit for bit (30 fits,
  including R's left-truncated right-censored fixture). Covered fits may
  return a different θ, finish faster or slower, and emit
  `CompetingSolutionsWarning` more often.
  - **Effect.** On the 62 truncated corpus cases at the default, misses fall
    from 26 to 0 (auglag), 22 to 3 (SLSQP) and 19 to 8 (trust-constr), and
    nothing newly raises. All three solvers verify the lower basin of the
    audit witness, which retires ADR 0007's SLSQP limitation. Six
    (case, solver) pairs verify a basin 2e-4 to 1.4e-3 nats per unit weight
    worse than before. Each better basin was reached only from a
    perturbation of the linear start, and they are recorded rather than
    retuned. On ADR 0007's cost designs, auglag is 1.4–6.7× faster, SLSQP up
    to 1.22× slower, and peak memory grows by at most 1.3 MiB at
    n = 10,000. Evidence is in `research/truncated-data-driven-start/`.
    (#239)

- **Fits with linearly dependent active rows can now report
  `converged=True`** (ADR 0015). This is a deliberate change in status
  reporting. The library gate used to call a point `inconclusive` as soon as
  its active Jacobian lost full rank, before fitting any multipliers. That
  covered every exponential fit whose MLE puts all support rows on their
  bound, and 62 of 133 scaled exponential fits. Where the rank veto fires, the
  gate now applies the Mangasarian–Fromovitz constraint qualification. The
  point is `verified` when the residual gates pass at all three activity
  thresholds, the equality and pin rows are independent, and the LP margin
  t* is at least 1e-3 at each threshold. Full-rank points take the old path
  and are bitwise unchanged. `verification["constraint_qualification"]`
  records `"LICQ"` or `"MFCQ"`, with `t_star` per threshold on the MFCQ path.
  A rank-deficient point that fails MFCQ stays `inconclusive`, and its reason
  names what failed. Exponential ordinal cutpoints
  (`Polr(distribution="exponential")`) and Laplace kinks keep the rank veto.
  Such fits now:
  - stop at their first verified attempt and rank as verified;
  - pass the profile-refit gate;
  - no longer warn as unverified fits. ADR 0014's ridge warning still applies
    to their covariance.

  Across the test suite, 216 points move from `inconclusive` to `verified`,
  and none leaves `verified`. The test checker's independent MFCQ certificate
  accepts every one. The four nonzero-offset exponential interval designs
  (auglag and SLSQP), the 62 scaled fits and the 36 sparse support-row cells
  now report `converged=True`. Failure retries no longer run on these fits:
  - unscaled constant-offset auglag fits take 0.82 s instead of 2.97 s at
    n = 10⁴, and 9.1 s instead of 62.9 s at n = 10⁵;
  - the n = 10⁵ trust-constr shift fit takes 26.5 s instead of 89 s.

  The gate costs one LP per distinct active set, about 0.03 s at 10⁴ active
  rows and 0.2 s at 10⁵. (#247)

- **Truncated fits now run a five-start search by default** (ADR 0007). This
  is an intentional default change with no deprecation period: a deprecation
  period would keep returning silently worse distributions. The truncation
  normaliser breaks the convexity of log-concave shift likelihoods, and
  truncated fits have certified competing local minima, which the single
  start missed because its raw success suppressed every retry.
  `OptimizerConfig.search_budget` and `OptimizerConfig.random_state` now
  default to `"auto"`. A fit in which some positive-weight row has a finite
  truncation bound runs K = 5 starts with the fixed seed 0. Every other fit
  runs K = 1 and draws a fresh seed, as before, with unchanged results and
  cost. An explicit integer K or seed, or `random_state=None` (a fresh,
  recorded seed), overrides the defaults; other strings raise `TypeError`.
  Existing truncated fits may return a different, better verified θ, take
  about five times as long, and warn. The new public
  `CompetingSolutionsWarning` is emitted by `fit()` when the search finds two
  or more distinct verified objective values (more than 1e-4 nats per unit
  weight apart). It describes them as "competing local minima or weakly
  identified directions", without claiming which. Exploration starts now draw
  from a child stream spawned from the seed, so the failure retries after K
  starts are exactly the K = 1 retries (K = 1 fits are unchanged; explicit-seed
  starts for K > 1 differ from the #208 draws). On the R left-truncated,
  right-censored reference fit every solver matches R's log-likelihood or
  exceeds it. Around the package start SLSQP still misses the lower basin of
  the audit witness (11 of 100 seeds reach it), a limitation that the data-driven start has since
  removed (#239, above). On the 62 truncated corpus cases with competing
  objectives, misses fall from 19 to 10 (SLSQP), 15 to 9 (trust-constr) and
  35 to 28 (auglag); no case regresses to a worse verified objective or newly
  raises. Peak memory is unchanged and time grows 1.7–8.3×. (#209)

- New `OptimizerConfig.search_budget` (K): the number of exploration
  starts a fit always runs, with no early stopping. Start 1 is the package
  start. The others are seeded perturbations of every free entry of θ at radii
  0.1, 0.1, 1 and 1 (repeating), projected onto the pins, monotonicity and
  exponential support rows and checked against them. A start with no feasible
  draw in 100 is reported as not run, never replaced. Candidates from all starts
  are ranked verified first, then by original NLL. `max_restarts` failure
  retries now run only when no exploration start is verified.
  `OptimizationResult.search` (new public `SearchDiagnostics`) records the start
  set, each start's outcome and NLL, the starts attempted and not run, the
  verified candidates, the distinct verified objectives (1e-4 nats per unit
  weight apart) and the exact gap to the runner-up; with `random_seed` it
  replays the search bit-identically. K = 1 reproduces earlier fits bit for
  bit, and profile refits always use K = 1. Its default is set by the
  truncated-fit entry above. (#208)

- Profile-likelihood refits must pass the gate. `confint(type="profile")` uses
  a pinned refit only if its log-likelihood is finite and it is verified
  (`converged=True`), with the pin as an equality row, on every solver. Before,
  SLSQP and trust-constr refits were accepted unconditionally, because their
  `kkt_residual` is `None`, and auglag only rejected KKT residuals above 0.1.
  Missing or inconclusive certificates are inner-fit failures (Laplace kinks
  too, until #279, above): a `ConvergenceWarning` and a `nan` endpoint under `parm=None`, or
  `RuntimeError` for an explicit `parm`. An auglag pin that is not honoured is
  now such a failure, with `nan` instead of `±inf`, as on the SciPy solvers.
  A verified refit that beats the fitted log-likelihood by more than 1e-4 nats
  per unit of total weight raises `RuntimeError("... better solution found
  ...")` for any `parm`. Refits now warm-start from `theta_` with the pinned
  entry replaced (they used to start from the default start) and run no
  multistart, so endpoints are local to the fitted basin. On the R-parity
  fixtures every refit verifies on all three solvers, and the intervals move by
  at most 8e-10. **Some profile intervals returned before now fail
  explicitly.** The private `_PROFILE_INNER_KKT_THRESHOLD` and
  `_PROFILE_INNER_PIN_TOL` are removed. (#207)

- Inference on an unverified fit warns, and values are unchanged. Each public
  call of `confint` (Wald and profile), `vcov`, `standard_errors`,
  `sandwich_vcov`, `sandwich_se`, `wald_test` and `confband` on a fit with
  `converged=False` emits one `ConvergenceWarning` naming the verdict and
  reason of its final certificate. Calls between these methods, and the tram
  and `Polr` `summary()`, stay silent. Nothing is refused: as in R, whose
  `confint`, `vcov` and `profile` never read `convergence`, the fit is used as
  computed, and returned values are bit-identical to before. The
  non-positive-definite `RuntimeError` of `standard_errors()`, which Wald and
  profile intervals reach first, also names the verdict on an unverified fit.
  Profile intervals on an unverified fit are conservative: their reference
  log-likelihood is at most the basin's maximum, so they can only be wider.
  (#229)

- A profile refit with no usable candidate is an inner-fit failure. Since
  #217 the optimiser raises `RuntimeError("... no finite, feasible candidate
  ...")` when no attempt is usable, and that error escaped
  `confint(type="profile")`: under `parm=None` the whole call aborted instead
  of warning and writing `nan`, and an explicit `parm` raised without naming
  the parameter or side. Any `RuntimeError` from a refit's optimiser is now an
  inner-fit failure: a `ConvergenceWarning` and a `nan` endpoint on that side
  under `parm=None`, or a `RuntimeError` naming the parameter and side, with
  the optimiser's error as `__cause__`, for an explicit `parm`. "Better
  solution found" still raises for any `parm`, and `ValueError`, `TypeError`
  and `NotImplementedError` (profile intervals on an `InteractionBasis`)
  propagate unchanged. (#230)

- Singular Hessians follow R's `vcov.mlt` (ADR 0014). `vcov()` called a
  Hessian singular only when `np.linalg.inv` raised. On Laplace or
  unconditional exponential exact data the log-density has no curvature, so
  the Hessian is singular along the shift of every Bernstein coefficient, and
  `inv` returned a meaningless inverse: on a Laplace fit every coefficient got
  the same SE of 5.9e7–7.4e7, or negative variances on SLSQP, and profile
  brackets started at ±1.76e8. A matrix is now singular when R's `solve()`
  would refuse it (LAPACK 1-norm reciprocal condition number below machine
  epsilon), for `H` and for the bordered active-set matrix. When neither can
  be inverted, `vcov()` returns R's ridge `inv(H + 1e-6·I)`, else
  `inv(H + 2e-6·I)`, with the warning "Hessian is not invertible, an
  approximation is used", and raises when both are singular. This replaces
  the pseudoinverse, which reported too-small variances along the flat
  direction. `regularize=None` raises on R's test. On the Laplace reference
  fit `vcov()` equals R's `vcov(fit)` on all three solvers (SE ≈ 447 for every
  coefficient, set by the ridge as in R). **Fits whose Hessian R refuses
  change**; every other fit is bit-identical. (#241)

- Profile refits start feasible. A refit warm-starts from `theta_` with the
  pinned entry replaced; when the pin broke monotonicity that start was
  outside the likelihood's domain, so trust-constr dropped its exact Hessian
  for SciPy's BFGS, which on Laplace data warned `delta_grad == 0.0` on every
  step that left the gradient unchanged (1,742 warnings in one
  `confint(type="profile")` call). Such a start, and a SciPy failure-retry
  start of a pinned fit that its pins make infeasible, now goes through the
  pin-aware projection exploration starts already use. Feasible starts are
  unchanged. Trust-constr BFGS fallbacks in profile refits fall from 6–10 per
  call to 0 on smooth fixtures, and the Laplace call emits no warning.
  Profile intervals on the R-parity fixtures move by at most 3.5e-12
  (relative) on all three solvers. (#242)

- Fixed coefficients are not estimated (ADR 0010). A coefficient set through
  `OptimizerConfig.lower`, `upper` or `fixed_params` was treated as estimated
  by inference: `vcov()` inverted the full Hessian, giving the fixed
  coefficient an SE and inflating the free SEs (0.484 against R's 0.383 on
  the witness), the Wald interval surrounded a known value, a profile on it
  raised the pin-conflict `ValueError` (aborting `parm=None`), and AIC/BIC
  counted it. **Pinned fits change:**
  - `vcov()` conditions on the fixed coefficients in every `regularize` mode,
    `V = P (Pᵀ H P)⁻¹ Pᵀ` with `P` selecting the free coordinates. Fixed rows
    and columns are exactly zero and the shape stays aligned with `theta_`;
    the free block equals R `mlt`'s `vcov()` with `fixed =`. R's `solve()`
    test and ridge act on the free block, and an active row on fixed
    coefficients only no longer enters the bordered form.
    `standard_errors()` is 0 on a fixed row, and `sandwich_vcov()`,
    `confband()`, Wald intervals and `wald_test()` use the conditional `V`.
  - `confint()` returns `[nan, nan]` on a fixed row for Wald and profile
    alike, with an explicit `parm` and with `parm=None`, with no refit and no
    warning (R gives `NA NA`).
  - `wald_test()` raises `ValueError` naming the row and coefficients when a
    restriction row's non-zeros all fall on fixed coefficients.
  - `n_free_params_`, `aic()`, `bic()` and `anova()` count only free
    coefficients, as R's `logLik` df (witness AIC 484.647, was 486.647); a
    model nested by pinning a coefficient now has one degree of freedom
    fewer, so `anova()` can compare it with the full model.

  Intentional differences from R: a fixed coefficient's SE is 0 where R has no
  entry, and `vcov()` keeps the full shape. Fits without fixed coefficients
  are bit-identical (a 168-output replay of 21 fits); the tram classes set no
  pins of their own. The
  `fixed_params` docstring no longer claims that `vcov()` reads the stored
  equality rows. (#231)

- Constraint rows that touch only fixed coefficients are validated and
  dropped (ADR 0010, Decision 7). Such a row is constant once the pins hold.
  Kept, it made every fit with an active one `inconclusive` ("rank-deficient
  or rank-sensitive active Jacobian") on all three solvers: two equal adjacent
  fixed coefficients (the `0 ≥ 0` row between them), `lower=c` with
  `fixed_params={1: c}`, `lower=0` on an exponential fit, and the profile
  refit at a fixed neighbour's value. **These fits now verify**, at θ within
  2e-7 (relative) of before, and match R `mlt(fixed=)`, which drops the same
  rows. A violated constant row, such as `lower` below the exponential
  support floor, raises `ValueError` (`ConstantRowError`) before solver
  setup, naming the row, the bound and the value; a profile refit pinned
  there remains an inner-fit failure. `_A_ineq_` and `mu_ineq` describe the
  reduced row set, and `build_constraint_matrices` / `build_constraints` take
  `fixed=` (both since removed, #316, below). Fits without a constant row are
  bit-identical (a 669-output replay of 51 fits). (#232)

- Profile intervals respect fixed coefficients (ADR 0010, Decision 6). Two
  defects in `confint(type="profile")` on fits with `lower`, `upper` or
  `fixed_params`, on all three solvers:
  - **Refits dropped the user's pins.** A refit replaced `fixed_params` with
    its own pin, so it profiled a larger model: on a fit with θ2 fixed, every
    profile raised "better solution found" (1.5 nats above the fit). Refits
    now keep every fixed coefficient and add their own pin.
  - **The bracket stepped past a fixed neighbour.** Monotonicity bounds a
    free basis coefficient by its nearest fixed basis neighbours,
    `c_l ≤ θ_j ≤ c_r`. The bracket ignored this, so the merged pins broke
    monotonicity and the pin-validation `ValueError` aborted the call, even
    for an explicit `parm` on a free coefficient (θ3 next to `upper=1.5`).
    The interval is now the likelihood-ratio set inside the parameter space:
    the bracket stops at `c`, and `c` is the endpoint when the likelihood
    ratio there is still below χ²₁, or when `θ̂_j = c` (a coefficient tied to
    a fixed one), without a warning.

  A refit at `c` that squeezes free coefficients between two equal fixed
  values pins them as well, an exact presolve; left as two opposite rows they
  made the refit `inconclusive`. Fits without fixed coefficients are
  bit-identical (a 63-output replay of 21 fits). (#233)

- A fit whose pins cover every coefficient is evaluated, not optimised (ADR
  0010, Decision 8). With every coefficient in `fixed_params`, SLSQP and
  trust-constr handed SciPy an empty free vector, and **the process aborted
  inside LAPACK** with nothing raised. This also hit a profile interval on a
  model whose only free coefficient was profiled. Now `optimize()` returns
  the pinned θ exactly, on every solver and for every mix of `fixed_params`,
  `lower` and `upper`, with no solver run. It is certified by the gate, with
  `n_iter = 0` and one search record. The log-likelihood matches R
  `mlt(fixed=)` with df 0. A nonfinite likelihood at the pins raises
  `RuntimeError`. auglag and `lower`/`upper` fits returned the same θ before;
  now they skip their iterations, and their messages and diagnostics change.
  (#243)

- A free basis coefficient between two fixed basis coefficients of equal
  value c is a fixed coefficient (ADR 0010, Decision 9). Monotonicity forces
  it onto c, so `optimize()` pins it there on every solver. Such fits were
  always `inconclusive`, because its two monotonicity rows made the active
  Jacobian rank-deficient; they now verify at θ = c exactly. Inference
  treats it as fixed: zero covariance, `[nan, nan]` intervals, no degree of
  freedom. The fit equals the one with the squeezed coefficient written into
  `fixed_params`, and matches R's written-out `mlt(fixed=)` fit (df 2).
  **Intentional R difference:** R's fit with only the two outer pins counts
  the squeezed coefficient (df 3) and gives it a finite Wald interval. The
  profile refits' private squeeze (#233) is now this rule. The
  `OptimizerConfig` is not modified, and no warning is given. (#245)

- `lower` and `upper` on an `InteractionBasis` fit raise
  `NotImplementedError` before fitting, on every solver, as `fixed_params`
  already did. They were silently ignored: the fit came back unpinned, and
  the model reported no fixed coefficients. Pinning entries of `vec_C(Θ)`
  stays deferred to its own design decision (#85). Fits without `lower` or
  `upper` are unchanged. (#244)

- A fit's default start now goes through the same projection as a given
  start when its pins make it infeasible. The linear start ignores
  `fixed_params`, so a pin outside its spacing (θ2 = −0.51 against
  `[0, 0.25, 0.5, 0.75, 1]`) gave attempt 0 a non-monotone start with an
  undefined likelihood. trust-constr then ran that attempt on SciPy's BFGS
  instead of the exact Hessian, sometimes warning `delta_grad == 0.0`.
  Attempt 0 now starts where `theta_start` would put it. On the three
  witnesses and a pinned truncated fit, every solver still verifies, with
  log-likelihoods within 2.6e-13 (relative) of before and θ within 2e-6
  (SLSQP) or 4e-8 (trust-constr). Fits whose default start is already
  feasible are bit-identical (a 51-fit replay). (#246)

- Restart selection prefers verified first-order convergence, then the lowest
  original NLL among finite, feasible attempts. Raw backend success and finite
  trial penalties cannot bypass the final checks. Only verified convergence
  stops retries early; attempt and iteration limits are unchanged. Fits whose
  raw success remains unverified can therefore take more retries. If none
  verifies, the best finite, feasible attempt is explicitly unconverged; if
  none is usable, `optimize()` and `fit()` raise `RuntimeError` instead of
  returning the start as a fitted solution. SciPy and auglag polished points
  compete with their originals under the same ranking, preserving the selected
  attempt's raw status and messages. (#206)
  The old audit's offset candidates are inconclusive under today's stricter
  rank gate, so its negative-offset accepted-point control does not retain
  that exact point with the production gate; see the
  [recorded and current-gate replay](research/restart-selection/README.md).

- Laplace fits at a kink are reported unverified. *(Replaced by the kink
  certificate, #279, above: such a point can now verify.)* When a movable,
  positive-weight exact row has `h = 0`, or rounding cannot resolve its sign,
  the smooth gate does not apply, and no nonsmooth check existed at this point.
  A finite, feasible point was then returned with `converged=False`, verdict
  `inconclusive` and a reason starting `unverified:`. `fit()` emits a
  `ConvergenceWarning` naming the raw solver message and that reason. The
  derivative chosen through `sign(0)=0` never certifies such a point: at
  `|t| + 0.5t` it would reject a true minimum, and where it vanishes it would
  accept the kink. A demonstrated primal violation is still `rejected`.
  Differentiable Laplace fits, including censored rows with endpoints at
  `h = 0`, use the ordinary gate and can verify. **Some Laplace fits that
  reported success before now report unconverged with a warning.** (#205)

- auglag diagnostics now describe the returned θ. `mu_ineq` and `lambda_eq`
  are the PHR estimates `max(0, μ − ρg(θ))` and `λ − ρh(θ)` at that θ: the
  multipliers whose stationarity `kkt_residual` reports. `rho_final` is the
  penalty in force there. When the lowest-KKT iterate is returned instead of the
  last one, an unconverged message names it. An accepted Newton-CG polish is a
  new candidate. Its KKT residual and multipliers are recomputed at the
  polished θ, and the message records both stages. A `LinAlgError` from the
  inner solver ends the run with `converged=False` and its own message (it was
  reported as "Maximum outer iterations" after 3 of 50). Inner solves that
  report `success=False` (mostly L-BFGS-B line-search exits) are counted in
  `AugLagResult.n_inner_failures` and named in any unconverged message. They are
  not fatal, because the KKT and stall tests judge θ itself. Outer-loop iterates
  are unchanged. The polish and active-covariance gates now read the updated
  multipliers. On the 76 auglag fits of the #174 audit corpus, θ is
  bit-identical in 75 and no status or verdict changes. The literal #162 normal
  design (rejected either way) is now polished. Active rows change only on the
  unconverged nonzero-offset exponential interval designs. On stall exits, the
  reported multipliers now certify exactly the
  reported KKT residual, which can be looser than the stale ones did. For
  example, the exponential shift/scale R fixture's NLL-scale stationarity
  residual is 2.8e-5 instead of 2e-7; its multipliers still match R to rtol
  1e-6. Interaction trust-constr takes no small initial barrier on BFGS: as on
  the shift path, the barrier goes only with the exact Hessian, and on BFGS it
  left exponential support rows infeasible (NLL 183.5 instead of 3.2 on the
  audit case). Interaction fits without support rows use the exact Hessian and
  its barrier since #256 (above). (#204)

- `OptimizationResult.converged` now describes the returned point's independent
  smooth first-order gate, after polishing, on `F = NLL / sum(weights)`.
  All solvers require finite original likelihood, normalised primal violation
  at most `1e-8`, nonnegative multipliers within `1e-8`, stationarity and summed
  complementarity at most `1e-6` at all three activity thresholds. Dependent or
  rank-sensitive rows and activity-sensitive results remain inconclusive
  (dependent rows can verify under MFCQ since #247, above);
  the returned parameters are never projected to obtain a pass. Raw success
  can become nonconvergence and raw failure can become verified convergence.
  `raw_success`, `raw_status`, `solver_message` and `verification` keep these
  facts separate, and convergence warnings include the verification reason.
  Movable positive-weight Laplace exact rows at zero (or unresolved rounding
  cancellation) remain unverified (replaced by #279, above); censored zero endpoints alone do not block
  smooth verification. Fitted values and restart ordering are unchanged. (#203)
  Cox R parity checks use a deterministic, verified SLSQP fit at unchanged
  tolerances; the seed-sensitive default auglag fit, rejected at this point,
  verifies since the active-set polish (#177, above).

- Auglag's stall tolerance no longer grows with `abs(F)`. Adding an objective
  constant cannot make the same nonstationary stall converge. Fit callbacks
  center valid `F` values at their first valid evaluation and use a fixed finite
  invalid-trial signal; undefined starts cannot set that reference. Standalone
  auglag also centers its inner objective for L-BFGS-B's relative stopping test.
  Fit-scoped L-BFGS-B defaults use `ftol=0` to preserve support feasibility and
  multiplier accuracy after centering; explicit auglag options are unchanged.
  Gradients, Hessians, original-weight likelihood reporting and candidate scores
  retain their units. Stricter stall statuses and changed restarts or estimates
  are intentional; independent convergence verification is #203 (above).
  ADR 0006 supersedes ADR 0004's objective-magnitude policies. (#202)
  The right-censored exponential shift/scale fixture now passes the independent
  checker, and the exponential-offset fixture matches R from all eleven starts.
  The exponential interaction fixture passes residual thresholds; its
  dependent active rows kept it inconclusive until MFCQ (#247, above).

- Exponential `trust-constr` fits with observation-wise support constraints
  use CSR constraint Jacobians and the `AugmentedSystem` factorization, avoiding
  SciPy's quadratic dense slack block. This includes scaled nonlinear rows,
  interaction models and pinned refits. Other fits retain their dense routing.
  The feasible set is unchanged; estimates can move at the gradient stopping
  tolerance. At n = 10,000 these fits exceeded 4 GiB without returning a point;
  they now stay under 175 MiB and 11 s, and an n = 100,000 shift fit under
  780 MiB. Their all-active support optima pass the test checker's MFCQ
  certificate (unscaled ones also its convex KKT certificate). They were
  reported `converged=False`, inconclusive on rank, until the library gate
  applied MFCQ (ADR 0015, #247). (#210)

- All three fit backends and auglag's Newton-CG polish now minimise
  `F = NLL / sum(weights)` (`NLL / n` without weights), including shift,
  interaction, scaling and pinned refits. Gradients, Hessians and penalty
  anchors use the same scale. Reported likelihood, information, covariance,
  scores and profile likelihood ratios retain the original statistical units;
  auglag multipliers retain NLL units, while KKT residuals and penalty parameters
  use `F`. Active covariance uses weight-normalised multipliers. Fitted values
  retain the same mathematical target, but numerical estimates, stopping
  statuses and restart counts can change. An explicitly supplied SLSQP `ftol`
  now applies to `F` rather than `n * F`, which can reduce accuracy at the same
  tolerance. Fit defaults are calibrated for `F`: SciPy `tol=1e-12`,
  trust-constr `xtol=tol`, and tighter auglag fit tolerances with a smaller
  initial penalty. Explicit auglag options and standalone defaults are unchanged.
  SciPy raw successes receive an SLSQP polish within the existing iteration
  budget for at most 1000 constraint rows unless `polish=False`; accepted
  stages retain both messages. This
  fixes the measured SLSQP exponential shift/scale likelihood regression and
  sparse trust-constr weight-sweep parameter drift. Auglag's saved outer
  iterates now prefer feasibility before KKT residual.
  Status compatibility is separate: exponential shift/scale examples (including
  the right-censored fixture) and the exponential interaction fixture reported a
  rejected auglag stall at this point, while retaining their fitted-value
  comparisons; #202, #177 and #247 (above) have since changed that. One exponential
  start-sensitivity expected failure now passes. Likelihood/parameter parity
  tolerances are unchanged. The exponential no-shift boundary guard now requires
  the ported independent checker's acceptance instead of an exact nonnegative
  floating-point coefficient.
  Final verification (#203) and translation invariance (#202) are covered
  above. (#201)

- Fits with `random_state=None` now record their freshly drawn seed as
  `OptimizationResult.random_seed` (`model.result_.random_seed`). Reusing it
  with the same data and settings replays restarts bit-identically on the same
  platform. Explicit integer seeds are recorded too; NumPy generators retain
  their existing behavior and report no seed. Correct the auglag documentation:
  mltpy's L-BFGS-B inner solver intentionally differs from the pinned alabama
  2025.1.0 / mlt 1.8-4 BFGS default; the solver itself does not change. (#200)

- `optimize()` validates finite, non-negative weights with a positive total
  before solver dispatch, using the same checks as `model.fit()`. Nonfinite
  pins, out-of-range fixed indices, conflicting boundary/fixed pins and pins
  that violate monotonicity now raise `ValueError` consistently on auglag,
  SLSQP and trust-constr. Errors name the parameter, expected input and
  received value. Matching boundary/fixed pins remain supported without
  redundant equality rows on the SciPy routes. (#199)

- Binary `Polr` and `OrdinalBasis(K=2)` fits now work with `trust-constr`.
  SciPy constraint assembly omits zero-row monotonicity blocks, including
  the interaction path, while retaining boundary and support constraints. (#198)

- Scaling with truncation and `InteractionBasis` with truncation now raise
  `NotImplementedError` before solver setup or likelihood evaluation,
  including derivatives, row scores and inherited tram fits. Truncated
  observations that are exact, and truncated interaction fits with scaling, are
  rejected too.
  Unscaled shift truncation and untruncated scaling/interaction remain
  supported. (#197)

- Reject `CensoredData` rows incompatible with the declared censoring regime
  before optimization and in direct likelihoods, derivatives and scores,
  including zero-weight rows and inherited tram wrappers. `NONE` accepts
  exact rows, `RIGHT` exact/right, `LEFT` exact/left, and `INTERVAL` all four
  patterns. Plain arrays remain exact data regardless of the declaration.
  Censored rows with equal finite bounds now raise `ValueError`; explicitly
  exact observations and positive-width intervals remain supported. (#196)

- Zero-weight observations contribute zero to likelihood values, gradients,
  Hessians and row-aligned scores, including supported truncation, scaling
  and interaction paths. They are masked before undefined numerical
  contributions are evaluated. Input validation and fitting setup still use
  these rows: neutrality at fixed parameters and geometry does not promise
  the same fit as deleting them. (#195)

- Remove the ±30 transformation clip from likelihoods, derivatives, row
  scores, prediction, residuals, confidence bands and Polr probabilities.
  Stable extreme-value and Cauchy tails preserve representable log-probabilities;
  nonfinite transformations, likelihoods and gradients raise explicitly.
  Polr evaluates level probabilities in log space, retaining upper-tail mass.
  Extreme-parameter values, fitted optima and inference may intentionally change;
  equivalent valid R reference likelihoods are preserved. Simulation uniform
  safeguards and support-boundary conventions remain unchanged. (#194)

- Correct upper-tail interval and truncation log-probabilities, including
  Polr's logit, probit and cloglog links. Tail differences use survival
  probabilities; only genuinely narrow intervals use a width-based midpoint
  rule. Values, analytical gradients, Hessians, row scores and intercept
  scores share the same rule, with stable derivatives at ulp-scale widths.
  Extreme-value tail differences avoid cancellation at every width, with
  higher intermediate precision for extreme trial log-probabilities.
  Upper-tail and truncated fits and optimizer trajectories can change. (#193)

### Added

- `beta_` on every tram wrapper (`BoxCox`, `Coxph`, `Lehmann`, `Colr`, `Lm`,
  `Survreg`, `Polr`): the shift coefficients with R `tram`'s sign, equal to
  `coef()` of the matching `tram` fit, so no sign flip is needed to compare
  with R. It is mltpy's β negated where `tram` fits `h − x·β` (`BoxCox`,
  `Lehmann`, `Lm`, `Survreg`, `Polr`) and unchanged for `Coxph` and `Colr`;
  each wrapper declares which. `Lm.coef_` (the `lm` coefficient) and
  `Polr.coef_` (mltpy's sign) are unchanged. (#330)
- `scaling=` with `base_distribution="exponential"` **with a shift block or a
  non-zero offset** on the default auglag solver
  (`MLT(..., base_distribution="exponential", scaling=X_s).fit(y, X=X_d,
  offset=o)`). The support rule `h(a|x_i) ≥ 0` is enforced exactly as one
  nonlinear row per training observation,
  `θ_b[0]·exp(0.5·x_s,i·γ) + x_d,i·β + offset_i ≥ 0` (ADR 0005 Decisions 2–3),
  for all four censoring types. R `mlt` has no support rule, so the reference
  (`reference/mlt_exponential_scaling_shift_*`) is a multi-start
  explicit-constraint `alabama::auglag` fit on mlt's likelihood, polished by
  Newton on its non-degenerate KKT system; θ, logLik and the multipliers
  match at `rtol=1e-6`. (#115)
- The same case on `solver="slsqp"` and `solver="trust-constr"`.
  `build_constraints(..., X_scale=)` passes the nonlinear support rows
  natively: SLSQP as an `ineq` dict, trust-constr as a `NonlinearConstraint`
  with the analytic Jacobian and the closed-form constraint Hessian
  `ScaledSupportConstraint.hessian(θ, v) = Σ v_i ∇²g_i`. scipy's BFGS default
  for that Hessian stalled at its iteration limit and warned
  `delta_grad == 0.0`. On the #115 fixture, all three solvers match the
  reference logLik at `rtol=1e-6`. trust-constr also matches θ at `rtol=1e-6`.
  SLSQP matches θ at `1e-4`: it stops about 3e-5 short along a flat direction.
  `fixed_params` works on both scipy solvers. `build_constraints` has since
  been removed (#316, below). (#116)
- `auglag_minimize(..., nonlinear_ineq=g)`: an optional smooth inequality
  block `g(θ) ≥ 0`, `g: θ ↦ (values, Jacobian)`, stacked below the linear rows
  with the same PHR penalty, multiplier update, KKT residual and ADR 0004
  stall test (working-set normals from `J(θ)`). `mu_ineq` lists the linear
  rows first. Without it the solve is unchanged. (#115)
- `ScaledSupportConstraint` / `build_scaled_support_constraint(p, X, X_scale,
  offset)` in `mltpy.constraints`: the scaled exponential support rows with
  their analytic Jacobian; `build_constraint_matrices(..., X_scale=)` returns
  them as `ConstraintMatrices.nonlinear_ineq`. On this path auglag solves in
  increment coordinates `δ = (θ_b[0], Δθ_b, β, γ)`, so `D θ_b ≥ 0` is a box
  enforced inside every inner solve: censored rows carry no `log h'` barrier,
  and a violated monotonicity row lets the smooth exponential extension fall
  exponentially in `γ` (a right-censored fit ran off to logLik `+1.5·10³`
  without it). The reported `constraint_A_ineq` holds the support rows as
  their Jacobian `J(θ̂)`. Both builder functions have since been removed
  (#316, below); `ScaledSupportConstraint` remains. (#115)
- `scaling=` with `base_distribution="exponential"` on the shift basis when
  there is no shift block (`MLT(..., base_distribution="exponential",
  scaling=X_s).fit(y)`). The support rule `h(a|x_i) ≥ 0` collapses to the
  linear row `θ_b[0] ≥ 0` (ADR 0005 Decision 2). All three solvers and all
  four censoring types fit it, and `θ_b`, `γ` and the log-likelihood match R
  `mlt(ctm(..., scaling = ~x_s, todistr = "Exponential"), fixed = c("Bs1(y)"
  = 0))` (cross-checked against `tram::Aareg(y ~ 0 | x_s)`; fixture
  `reference/mlt_exponential_scaling_*`). `MLT.__init__` now rejects the
  combination only on an `InteractionBasis`. A shift block (`X` with columns)
  or a non-zero `offset` makes the row non-linear in `γ`; auglag fits that
  case since #115, SLSQP / trust-constr raise `NotImplementedError` (#116).
  (#114)
- `auglag_minimize(..., bounds=(lb, ub))`: optional box bounds enforced inside
  every inner L-BFGS-B solve (box-constrained augmented Lagrangian, Birgin &
  Martínez 2014). Bound multipliers are returned as `nu_lower` / `nu_upper`,
  and the KKT residual and ADR 0004 stall test are projected onto the box.
  The scaled exponential path uses it for `θ_b[0] ≥ 0`. There the smooth
  extension `log f(h) = −h` makes the objective fall like
  `−t·Σ exp(0.5·x_s·γ)` below the row, so the PHR subproblem over `ℝⁿ` has no
  minimiser. (#114)
- `build_constraint_matrices` / `build_constraints` accept `q_s=` (number of
  trailing `γ` columns) for the exponential support row under scaling. Both
  have since been removed (#316, below). (#114)

- `BoxCox(..., interacting=...)` — stratified / fully-interacting Box-Cox
  models `h(y|x) = (a(y) ⊗ b(x))ᵀ vec(Θ)` through the convenience surface,
  mirroring `Coxph(..., interacting=...)`. Accepts a `BernsteinBasis`,
  `OrdinalBasis`, or `OneHotBasis` (categorical strata) x-basis and combines
  with `scaling=` for the scaled-interaction (`stram`) model
  `([a(y) ⊗ b(x)]ᵀ vec(Θ))·exp(0.5·x_s·γ)`, exposing `Theta_` and `gamma_`.
  Exact data only: censored rows raise `NotImplementedError`. `γ`, `Θ`,
  log-likelihood, distribution, density and quantile match R
  `tram::BoxCox(y | s ~ 1 | z)` at `rtol=1e-6` (quantiles with an absolute
  tolerance scaled by the support width) (fixtures
  `reference/stram_onehot_bs_boxcox_*`). (#107)
- `Lm(..., interacting=...)` — stratified / fully-interacting normal linear
  models `h(y|x) = (a(y) ⊗ b(x))ᵀ vec(Θ)` with the order-1 Bernstein `a(y)`,
  so `Y | x` is normal with an `x`-dependent mean and standard deviation.
  Accepts a `BernsteinBasis`, `OrdinalBasis`, or `OneHotBasis` x-basis and
  combines with `scaling=` for the scaled-interaction (`stram`) model
  `([a(y) ⊗ b(x)]ᵀ vec(Θ))·exp(0.5·x_s·γ)`, exposing `Theta_` and `gamma_`.
  `sigma_` / `intercept_` / `coef_` raise `NotImplementedError` on this path
  (no single lm mapping when Θ varies with `x`). Exact data only: censored
  rows raise `NotImplementedError`. `γ`, `Θ`, log-likelihood, distribution,
  density and quantile match R `tram::Lm(y | s ~ 1 | z)` at `rtol=1e-6`
  (tram's polynomial `(1, y)` basis maps onto the order-1 Bernstein basis
  exactly) (fixtures `reference/stram_onehot_lm_*`). (#109)
- `Survreg(..., interacting=...)` — non-proportional / stratified parametric
  survival models `h(t|x) = (a(log t) ⊗ b(x))ᵀ vec(Θ)` through the
  convenience surface, with the log-time `LogBernsteinBasis` as the y-axis
  of the tensor product and the family's link (weibull, lognormal,
  loglogistic). Accepts a `BernsteinBasis`, `OrdinalBasis`, or `OneHotBasis`
  x-basis and combines with `scaling=` for the scaled-interaction (`stram`)
  model `([a(log t) ⊗ b(x)]ᵀ vec(Θ))·exp(0.5·x_s·γ)`, exposing `Theta_` and
  `gamma_`; `survival()` / `hazard()` take the parallel `X_scale=`. Exact
  event times only: censored rows raise `NotImplementedError`. For all three
  families `γ`, `Θ`, log-likelihood, survivor, density, hazard and quantile
  match R `mlt::ctm(log_first = TRUE)` at `rtol=1e-6`, and `γ` matches
  `tram::Survreg(y | x ~ 1 | x_s)` (class `stram`) (fixtures
  `reference/stram_logbs_bs_<dist>_*`). (#110) `interacting=` is inserted
  before `scaling=` (matching `BoxCox` / `Coxph` / `Colr`), so a call that
  passed `scaling` positionally as the fifth argument must now pass it by
  keyword.
- Worked notebook `docs/examples/07_stratified_heteroskedastic.ipynb` — a
  non-proportional Cox model (Bernstein-t ⊗ Bernstein-x) with a scaled
  baseline via `Coxph(interacting=..., scaling=...)`: fit and LR test on `γ`,
  interpretation of `Theta_` (control-point values of the stratified
  baseline) and `gamma_` (the `exp(0.5·x_s·γ)` pivot), prediction and
  quantiles with `X_scale_new`, and an R-parity check against the
  `stram_bs_bs_mev_*` fixture. Cross-referenced from notebooks 04 / 05, whose
  stale "scaling + interacting is out of scope" takeaway is corrected. (#111)
- R-parity fixtures `reference/stram_bs_bs_normal_*` for the base
  `ConditionalTransformationModel(basis=InteractionBasis(...), scaling=...)`
  path (`mlt::ctm`, Bernstein-y ⊗ Bernstein-x, Normal base), materialised with
  R 4.6.1 / mlt 1.8.4. The previously skipping ratchets now run: `γ`, `Θ` and
  log-likelihood match R at `rtol=1e-6` and `γ`'s variance at `rtol=1e-4`.
  This MLE has an active monotonicity row, so the R fit is polished with
  mlt's projected `spg` optimiser instead of the unconstrained BFGS step the
  sibling `stram_*` blocks use (the default alabama fit stopped ~5e-5 short
  on `γ` and ~1e-8 infeasible). (#125)

### Changed

- `plot()` on `BoxCox`, `Coxph`, `Lehmann`, `Colr`, `Lm` and `Survreg` is the
  model's own `plot()`. On a fit with `interacting=`, `plot(y, X=rows)` draws
  one conditional CDF and density curve per row of `X`, labelled `F(y|x)` and
  `f(y|x)`, where it used to raise from `predict`. Shift fits draw the same
  data, labels and titles as before; a scaled fit still raises. (#331)
- `result_.verification["per_threshold"]` records `ranks`, the numerical ranks
  of the active Jacobian, at every activity threshold of every fit. Smooth
  fits verified under LICQ used to leave it out. Verdicts, reasons and fits are
  unchanged. (#332)

### Removed

- From the documented `mltpy.constraints` module (none was in `__all__`):
  `build_constraints`, `build_constraint_matrices`, `BoundaryConstraint`,
  `build_scaled_support_constraint` and the SciPy conversions
  `MonotonicityConstraint.as_scipy_constraint` / `.as_LinearConstraint`.
  No fit used them: every solver and the gate read a fit's rows from
  `_rows.FitRows`, which now builds its row blocks once and its pins once.
  `MonotonicityConstraint.as_matrix`, `ConstraintMatrices`,
  `ScaledSupportConstraint`, `build_constraint_matrices_interaction`,
  `fixed_only_rows` and `ConstantRowError` remain. (#316)

### Fixed

- **Quantiles and simulations of scaled `Survreg` fits were wrong.**
  `predict(what="quantile")` evaluated `h_0` with a Bernstein polynomial in
  `y`, also where the response basis works in `log y`, so it inverted the wrong
  function and `F(Q(p)) ≠ p`. This affected every `Survreg` fit with
  `scaling=`, and every `ConditionalTransformationModel` on a
  `LogBernsteinBasis`, scaled or not and whatever its censoring. `Survreg`
  without `scaling=` was not affected. `simulate()` draws from the same
  quantiles and was wrong too. `h_0` now comes from the fitted response basis,
  so `F(Q(p)) = p` to `atol=1e-8` where the quantile is found by bisection, and
  scaled `Survreg` quantiles match R `predict(type = "quantile")` to
  `rtol=atol=1e-3` for all three distributions. Unscaled right-censored fits
  use R's grid instead (#301, below). Coefficients, log-likelihoods and every
  other prediction type were not affected. **Recompute quantiles and
  simulations from such fits.** (#302)
- `Lm`'s `sigma_`, `intercept_` and `coef_` under `scaling=` raise with a
  message that points to `gamma_`, `beta_` and `predict()`; it named a
  `beta_coef_` attribute that does not exist. (#330)
- With `OptimizerConfig(verbose=True)`, a fit on an `InteractionBasis` warns
  of each attempt that is not verified, as shift fits do and the option
  documents; it used to stay silent. On SLSQP and trust-constr the warning's
  `raw success=` is now the solver's own status, where it was the SLSQP
  refinement's after a refined attempt. Fits are unchanged. (#328)
- `predict()` on a shift-basis model, for every `what` but `"quantile"`,
  raises a `ValueError` naming `X_new` where it used to pass silently or fail
  with a raw numpy error: `X_new` omitted on a fit with covariates (`x·β` was
  dropped), `X_new` given on a fit without covariates (it was ignored), or
  `X_new` with the wrong number of columns. On the same targets a single row
  of `X_new`, `offset_new` or `X_scale_new` broadcasts against the `m` values
  of `y_new`, and a wrong `offset_new` or `X_scale_new` raises a message that
  names it (`offset_new has 5 rows, expected 1 or 20 …` in place of
  `offset must have shape (20,) …`). Values on valid input are unchanged bit
  for bit; they now come from the new private fitted-transformation module,
  the single place where the parameter layout is split. (#317)
- `survival()` on `Coxph`, `Lehmann` and `Survreg` returns
  `predict(what="survivor")`, the base distribution's survivor function at
  `h`, instead of `1 − predict(what="distribution")`. In the upper tail,
  where `F` rounds to 1, the old form returned 0 or lost its relative
  precision although the survivor is representable. A `Coxph` at
  `h ≈ 4.13` now returns R `predict(type = "survivor")`'s 9.6e-28, where it
  returned 0. Elsewhere values move only by roundoff. (#314)
- A missing or infinite response raises `ValueError` in `fit()` and `score()`
  before any optimisation, and the message counts the entries and gives their
  first indices. A NaN used to pass validation and fail later with an error
  about the likelihood. A plain `y` must be finite. In `CensoredData`, `lower`
  and `upper` must not be NaN and `exact` must not be infinite; infinite bounds
  and a NaN `exact` still encode censoring. mltpy does not drop missing rows as
  R's `na.omit` does, because that would change `n` and the weights silently.
  (#308)
- Right-censored quantiles invert the CDF grid with R's own interpolation, a
  port of `spline(method = "hyman")` and `approx`, where SciPy's not-a-knot
  cubic spline was used. At R's coefficients they match `qmlt` to `rtol=1e-6`,
  and fitted `Coxph` quantiles are now tested against R at `rtol=1e-5,
  atol=2e-5` instead of `1e-3, 7e-4` (#304). A CDF grid at most 1e-7 below its
  running maximum is inverted on that maximum; a larger drop raises
  `InfeasibleParameterError`. R stops on both. (#303)
- Right-censored quantile prediction (`predict(what="quantile")` on an
  unscaled shift fit) evaluates `h` on R `qmlt`'s grid as R does. The grid
  runs from 0 to `b` with `F = 0` at `y = 0`. On `[a, b]`, `h_0` now comes
  from the response basis rather than an inline Bernstein formula, with the
  same values to `rtol=1e-12`. On `(0, a)` it is R's linear extrapolation
  from `a` in the basis's own coordinate (`y`, or `log y` for `Survreg`),
  replacing the polynomial's. `Survreg` no longer has its own copy of the
  inversion, which started the grid at `a`. It now shares the model's
  routine, and the model's saturation warning, which now points at the
  caller of `predict()`. `Coxph` and `Survreg` grid `h` matches R
  `predict(type = "trafo")` to `rtol=1e-6`, and their quantiles match R's
  within the existing grid band, since tightened (#303, above). Quantiles that
  saturate at the lower end now return 0 on `Survreg`, as on the other classes;
  they used to return `a`. Other `Survreg` quantiles move by up to 8e-4
  relative in the existing tests. Exact, left- and interval-censored, scaled,
  interaction and `Polr` quantiles are unchanged. A right-censored fit on any
  other response basis (such as `LogBasis` or `PolynomialBasis`, outside the
  constructor's typed `BernsteinBasis | InteractionBasis`) used to get
  quantiles from the Bernstein formula whatever its basis. It now raises
  `TypeError` there. (#301)
- `Polr.score()` takes the same ordinal labels as `Polr.fit()` (a sequence,
  an ndarray or a pandas ordered `Categorical`/`Series`) and encodes them
  with the fitted levels. It used to inherit the continuous `score()`, which
  sent raw labels to `OrdinalBasis` and failed for every label type. On the
  training data, with the same weights and offset, it returns the fitted
  log-likelihood; on new data it matches R `logLik(<Polr>, newdata =, w =)`
  at R's coefficients to `rtol=1e-6` for the logistic, probit and cloglog
  links. A label outside the fitted levels raises a `ValueError` naming `y`
  and the levels. (#292)
- Shift-path `Survreg` (log-time `LogBernsteinBasis`):
  `residuals(type="score")` failed on a bare `assert`, and
  `fitted_transformation()` raised a `NotImplementedError` that called the
  model an `InteractionBasis` model. Both now work. Score, Cox-Snell and
  deviance residuals match R's `residuals()` and survivor at R's θ, and
  `fitted_transformation(y)` returns `B(log y)·θ_b`, R's baseline trafo, to
  `rtol=1e-6`. Both still raise `NotImplementedError` for `InteractionBasis`
  models, and the message names that basis. (#291)
- `base_distribution="exponential"` with an offset on the shift path:
  `optimize()` lifted the start to the support floor `c = max(0,
  max_i(−offset_i))` with `np.maximum(θ_b, c)`, which flattened the leading
  Bernstein coefficients. Then `h'` vanished at the lower support end and
  ‖∇ℓ‖ was ~8e7 at the start, against ~5e2 at the parallel lift. On the #115
  fixture, SLSQP's first step overflowed `exp(0.5·x_s·γ)` (numpy
  `RuntimeWarning`; no fit with `max_restarts=0`). Unscaled, both SLSQP and
  trust-constr reached their iteration limits. The start now lifts in
  parallel (`_initial_theta(..., support_floor=c)`), as the restarts already
  did, keeping an `upper` pin. On the #115 fixture every solver now converges
  on its first attempt.
  SLSQP's θ now lands 3.5e-6 from the reference instead of 3e-5, and its test
  tolerance tightens from 1e-4 to 1e-5. Fits without an offset, or with
  `offset ≥ 0`, are unchanged. (#165)
- `base_distribution="exponential"`: a both-finite interval row whose lower
  endpoint lies below the support (`h(l|x) < 0`) now scores R's `pexp` value.
  It is `log F(h(u|x))`, or `−inf` once `h(u|x) ≤ 0`, matching mlt's
  `logliki` / `scorei`. Before, it got a finite value that was too large and
  could exceed 0: on the #163 design ℓ was −194.0 at an infeasible SLSQP trial
  point, against −243.7 at the nearby feasible one. The value is continuous at
  the support boundary. The lower-endpoint score weight is 0 below the
  support. Within the 1e-7 support tolerance it keeps its feasible-side value,
  so solvers that meet the support row only to round-off still see a
  consistent gradient. Fits that never evaluate below the support, including
  every scale-only auglag fit and every R fixture, are byte-identical.
  (ADR 0005, #164 amendment) (#164)
- Censored fits with `base_distribution="exponential"` and `scaling=` no
  longer emit spurious numpy `RuntimeWarning`s. Before the fix, every
  interval-censored fit warned on all three solvers, including when the NLL
  was evaluated at the feasible optimum. The exponential `log F` now returns
  its exact `−inf` at `h = 0` and its NaN outside the support without a
  warning, as the laplace branch already did. `_log_diff_ndtr` does the same
  for the `−inf − (−inf)` ratio of a zero-width interval at `h = 0`. The
  right-, left- and interval-censored gradients are no longer accumulated
  once ℓ is non-finite: the gradient is undefined there, and the likelihood
  raises `InfeasibleParameterError` instead of returning it. That removes the
  overflow of the capped Mills weight times `f_i > 1` at zero-probability
  rows. Overflow at a finite ℓ still warns. Fitted θ and logLik are
  byte-identical. (#163)
- `score(..., X_scale=...)` now includes scaling for both shift and interaction
  models. Scaled fits require an explicit scaling design, including when scoring
  training data; unscaled fits reject it. Missing or invalid designs raise
  `ValueError` instead of returning an incorrect likelihood or a matrix error.
  (#144)
- Auglag stalled early on `InteractionBasis` fits and reported
  `converged=True`. On a trial step that left the column-wise monotone cone, the
  interaction objective returned `(inf, 0)`. That stalled the inner L-BFGS-B
  line search: on the `stram_bs_bs_mev` fixture the fit stopped at NLL ≈ 2248
  (optimum ≈ 893, ‖∇‖∞ ≈ 366), and the feasible-and-stalled exit accepted the
  unmoved point. Only the Newton-CG polish rescued the fit, leaving Θ about
  1e-5 off the optimum. The objective now matches the shift path: it returns a
  finite penalty (1e10) and the subgradient of the monotonicity violation. The
  stall exit now refits the multipliers at the stalled point (equality rows
  with any sign, active inequality rows with μ ≥ 0) and requires both the
  unexplained gradient and the duality gap to be at most
  `theta_tol^(2/3)·(1 + |f|)` (Gill–Murray–Wright U3, applied to the projected
  gradient); otherwise auglag stops with `converged=False`. An active
  constraint therefore no longer excuses gradient in parameters it does not
  constrain. `Coxph(interacting=...)` with or without
  `scaling=` now reaches the MLE on its first attempt without the polish, and Θ
  / survival / hazard match R at `rtol=1e-6` (previously `1e-4`). Decision
  record: `docs/adr/0004-auglag-stall-acceptance.md`. (#134)
- The finite infeasibility penalty could be returned as a fitted result when a
  valid weighted likelihood exceeded it. With every weight 1e8, the
  interaction fit settled on the 1e10 penalty as "NLL 1e10" and `fit()` raised
  `InfeasibleParameterError` from the Hessian, and a weighted shift-path
  `Coxph` reported log-likelihood −1e10. The penalty is now
  `max(1e10, 1e6·(1 + |NLL(θ_init)|))`, so it stays above the fit's own
  feasible values. Restart selection, the fallback and the polish now score
  every candidate by the unpenalised likelihood and discard any whose θ is
  infeasible. Unweighted fits are unchanged. (#134)
- Regression coverage for the false auglag stall reported in #142
  (Bernstein-y order 6 ⊗ Bernstein-x order 3, n = 1000: `converged=True`, no
  warning, log-likelihood −2604.7 against −1403.9 at the optimum, KKT residual
  114). The #134 fixes above (merged in #136) resolve it;
  `tests/test_interaction_stall.py` now pins the issue's data and configuration
  at n = 1000 and n = 2000: first-attempt convergence with no
  `ConvergenceWarning`, a KKT residual at the
  floating-point floor, and log-likelihood (`rtol=1e-6`) and Θ (`rtol=1e-3`;
  stacked active monotonicity rows leave Θ weakly determined) parity with an
  R `mlt` fit polished with the projected `spg` optimiser (fixtures
  `reference/interaction_stall_*`, data written by
  `reference/write_interaction_stall_data.py`). The stationarity check in
  `TestAuglagFirstAttempt` is now relative to |f| (`1e-8·(1 + |f|)`) instead
  of an absolute 1e-6, which the scaled fit met with 6% headroom and failed
  on another platform. (#142)
- The exponential-link R reference `reference/mlt_exponential_*.txt` came from
  a plain `mlt()` fit that stalled against the `dexp` −Inf barrier while
  reporting `convergence = 0` (stored logLik −154.91), and its test only
  checked `ll_py ≥ ll_R − 0.5`, so it passed trivially. The fixture is now an
  explicit-constraint `alabama::auglag` fit on mlt's own likelihood under the
  lower-support-end rule `θ_b[0] ≥ 0` (ADR 0005), multi-started, with the KKT
  active set and multipliers checked in R and `mlt(fixed = c("Bs1(y)" = 0))` as
  a cross-check (logLik −7.5084028). The max-extreme-value fixture
  `reference/mlt_maxextrval_*.txt` had a milder version of the same symptom:
  no barrier, but plain `mlt()` reported `convergence = 0` about 1.8e-6 short
  in θ (1.8e-8 in logLik) along a flat face where two monotonicity rows are
  active. It is regenerated by the same multi-start route (shared helper
  `.auglag_reference()` in `reference/generate_reference.R`, which enforces
  start agreement and the KKT active set, multipliers and stationarity with
  `stopifnot`), with plain `mlt()` as the cross-check.
  `test_integration_r_reference_new_distributions` now compares mltpy's fitted
  logLik and θ with both fixtures at `rtol=1e-6`; θ uses `atol=1e-10` for
  max-extreme-value and `atol=1e-7` for the exponential case, whose
  `θ_b[0] ≥ 0` row mltpy's auglag resolves to ~1e-8. The auglag
  `exponential_n50_seed43` fixture already enforced the lower-support-end
  rows explicitly and is unaffected. mltpy's fitting code is unchanged. (#156)
- `InteractionBasis` with `base_distribution="exponential"` enforced no support
  rule: only the Kronecker monotonicity rows were built, so the exact-data
  log-likelihood was unbounded and the fit ran off to `h → −∞` (issue
  reproduction: `converged=False`, logLik +7986, `Θ[0] ≈ −3·10⁴`, CDF at `y = a`
  ≈ −1e13). ADR 0005's lower-support-end rule now applies on the unscaled
  interaction path as one linear row per training observation,
  `(a(a) ⊗ b(x_i))ᵀ vec(Θ) ≥ −offset_i`, via
  `build_constraint_matrices_interaction(nonneg_lower=True, X=..., offset=...)`.
  Auglag, SLSQP and trust-constr all honour the non-zero right-hand side, and
  the reproduction now converges at logLik −3.756 with `h(a|x_i) ≥ 0`. Because
  `b(x)` is non-linear in `x`, the training rows do not cover new `x` even
  inside the hull, so `predict` on this path emits the #157 `h(a|x) < 0`
  `UserWarning` (values unclamped), and quantiles for `p < F(a|x)` use the
  support-atom wording, which `simulate()` drops as on the shift path (#159).
  The interaction quantile clip message now comes from the shared helper.
  `scaling=` + `InteractionBasis` + exponential stays rejected. Recorded as an
  amendment to ADR 0005. (#158)
- Shift path + `base_distribution="exponential"`: the support rows ignored
  `offset`, so ADR 0005's rule `h(a|x_i) = θ_b[0] + x_i·β + offset_i ≥ 0` was
  not enforced. A negative offset left the support on every training row
  (issue reproduction, offset −0.5: logLik +94.87 instead of −5.13, in-sample
  CDF at `y = a` of −0.649, `converged=True`). A positive offset pinned the fit
  at `h(a|x_i) = offset_i`, a spurious atom of mass `1 − e^{−offset}` at `a`.
  The rows are now `θ_b[0] + x_i·β ≥ −offset_i`; without covariates they
  collapse to the single row `θ_b[0] ≥ max_i(−offset_i)`. They are built by
  `build_constraint_matrices(..., offset=...)` / `build_constraints(...,
  offset=...)` (both since removed, #316, above) and honoured by auglag, SLSQP
  (`S θ − b`) and trust-constr (`lb = b`), including under `fixed_params`.
  Starts and restarts lift `θ_b[0]` to `max(0, max_i(−offset_i))`, and the
  auglag Newton-CG polish checks the support rows too. Both signs of the
  reproduction now reach logLik −5.1326 with `θ_b` shifted by exactly
  `−offset`. New R reference `reference/mlt_exponential_offset_*` (per-row
  offset + covariate): an explicit-constraint `alabama::auglag` fit on mlt's
  likelihood, Newton-polished on its active set and cross-checked by an exact
  LP + `mlt(fixed=)` decomposition. All three solvers match it at logLik
  `rtol=1e-6`. With `offset=None` nothing changes. Recorded as an amendment to
  ADR 0005. (#160)

### Performance

- **The Bernstein cache is bounded by retained bytes.** Before, 32 different
  10⁵-row prediction batches left 561.52 MiB of cached arrays at order 6 and
  1.55 GiB at order 20, because the two global caches were capped only by entry
  count. Now:
  - The raw design-matrix cache is gone.
  - The assembled `(B, dB)` cache is an LRU of at most 64 MiB of arrays and
    key bytes, and 32 entries. An entry larger than that is returned without
    being stored.
  - A module lock covers lookup, insert and eviction, so the bound holds under
    threads.
  - `fit`, `confint`, `optimize` and `_optimize` keep their training design in
    a per-call holder instead. A fit never touches the global cache, leaves
    nothing behind, and is not slowed by the bound, even when its design is
    larger than 64 MiB.
  - Numerical output is unchanged everywhere.
  - Costs: `score()` or `residuals()` on the training data after a fit, and
    each profile `confint`, build the design once more.
  - `BernsteinBasis.derivative(y, order=1)` now returns the cached read-only
    `dB`, with values identical to before.
  (#219)
- **A fit prepares its censoring groups once.** Before, every likelihood,
  gradient and Hessian evaluation rebuilt the masks of the exact, censored and
  truncation groups and sliced the bounds, `X`, `weights`, `offset` and
  `scaling` again. Now:
  - A shift fit builds these once and passes them to its own evaluations:
    the restarts, the polish, the gate and the kink rows. Nothing holds them
    after the fit returns.
  - The public likelihood, score and Hessian functions behave as before.
  - Numerical output is identical, checked bit for bit on a 77-case corpus.
  - Fits are 24–32% faster on 2,000–5,000-row right-censored, interval and
    truncated workloads. Peak memory does not change, except for a 3% rise
    on the truncated workload.
  - Costs: a fit keeps about 50–100 bytes per row while it runs.
  (#220)
- **A fit validates its likelihood inputs once.** Before, every likelihood,
  gradient and Hessian evaluation of a shift fit validated its inputs again,
  checked that they were the arrays its prepared rows came from, and chose
  the censoring's kernels. With zero-weight rows, validation evaluated the
  basis on those rows each time. Now:
  - A shift fit builds one evaluator for its data. It validates the inputs
    once, chooses the censoring's kernels once, and evaluates the
    likelihood, gradient and Hessian from the parameters alone.
  - The public likelihood, score and Hessian functions behave as before,
    with the same validation order and error messages.
  - Numerical output is identical, checked bit for bit on #220's 77-case
    corpus.
  - Fits are 3–4% faster on #220's three workloads. One evaluation is
    2–16% faster with gradient and 9–44% faster without, or 9–38% and
    26–73% with 10% zero-weight rows.
  (#300)
- **Scaled gradients no longer copy the design.** On scaled fits the gradient
  of the basis coefficients over exact rows scaled every row of the design
  matrix by `f = exp(0.5·x_s·γ)` on each evaluation. It is now computed as
  `Aᵀ(f ∘ w)`, with no `n × k` copy. Now:
  - One objective-and-gradient evaluation of a 100,000-row interaction fit
    with 28 coefficients takes 1.54 ms instead of 2.30 ms, with a traced peak
    of 6.1 MiB instead of 26.8 MiB.
  - Unscaled fits, all values and log-likelihoods, and the β and γ gradient
    blocks are bitwise unchanged. Scaled basis-coefficient gradients change by
    at most 5.6e-14 relative.
  - Of the suite's 1,245 scaled fits, 37 stop at slightly different points.
    One raw auglag fit with `polish=False` stalls closer to the optimum, so
    its verdict moves from `rejected` to `inconclusive`. On a degenerate
    scaled interaction fit, both solvers find better verified points (#295).
  (#221)
- **Interaction predictions no longer build the tensor-product design.** On an
  `InteractionBasis`, every `predict()` output except `"quantile"` contracts
  `Θ` with the covariate basis first, and so needs one `m × p` matrix instead of
  two `m × (p·q)` ones. Now:
  - For 100,000 rows and 28 coefficients the CDF takes 2.0 ms instead of
    10.5 ms and the density 1.3 ms instead of 9.9 ms, with a traced peak of
    6.9 MiB instead of 48.2 MiB. At 100 rows both are about four times as fast.
  - Values agree with the old formula to `rtol=1e-10, atol=1e-12` on all 13
    outputs.
  (#218)

## [0.4.0] — 2026-05-25

### Performance

- Assembled Bernstein `(B, dB)` caching — `BernsteinBasis.evaluate_with_derivative`
  (and `evaluate`) now memoise the *assembled* design-and-derivative pair on
  `(order, support, y.tobytes())`, alongside the existing `_bernstein_matrix`
  cache. The inner cache already covered the raw power op, but the optimiser's
  hot path still re-ran the support scan and rebuilt `dB` via `np.pad` + subtract
  on every one of the ~130 likelihood evaluations per fit — even though both
  matrices depend only on `y`, never on `θ`. A cache hit now collapses
  normalise + B + dB into a single dict lookup (≈ **12 µs → ≈ 0.2 µs** per call
  at n=50/order=6). Content keying (not `id`) makes the censored `cd.exact[mask]`
  slice pattern — fresh arrays with stable content — hit the cache. Cached
  matrices are read-only; the cache is a bounded LRU (`maxsize=32`) with the same
  thread-safe `move_to_end` hit-path guard. (#95)

### Added

- Tensor-product interaction basis — `InteractionBasis(y_basis, x_basis)`
  enables fully-interacting CTMs `h(y|x) = (a(y) ⊗ b(x))ᵀ vec(Θ)`. Wire it
  into any model via `ConditionalTransformationModel(basis=InteractionBasis(...))`
  or via `Coxph(..., interacting=...)` for the non-proportional / stratified
  survival flavour (crossing survival curves). The shaped coefficient matrix
  is exposed as `model.Theta_`; `coef_` returns it as 2-D. Monotonicity is
  enforced column-wise, `(D ⊗ I_q) @ vec(Θ) ≥ 0`, requiring a non-negative
  partition-of-unity x-basis. Exact (non-censored) data only in this release.
  Design recorded in `docs/adr/0001-tensor-product-interaction-basis.md`;
  worked notebook at `docs/examples/04_interacting_terms.ipynb`.
- Scaling terms (heteroskedastic / scaled-baseline) — `scaling=` kwarg on
  `BoxCox`, `Coxph`, `Colr`, `Lm`, and `Survreg` mirroring R
  `tram::*(scale = ~x_s)`. The transformation becomes
  `h(y|x) = h_0(y)·exp(0.5·x_s·γ) + x_d·β`; the fitted vector gains a `γ`
  block exposed as `model.gamma_` / `feature_names_scaling_`, and `summary()`
  adds a *Scaling coefficients* block with Wald SEs. Predict-side methods take
  a parallel `X_scale_new=` (or `X_scale=` on `survival`/`hazard`). `γ` is
  sign- and magnitude-aligned with R (no flip). Design recorded in
  `docs/adr/0002-scaling-terms.md`; worked notebook at
  `docs/examples/05_scaling_terms.ipynb`.
- `Survreg` — parametric survival model on the log-time scale (R
  `tram::Survreg`). Fits `h(log t)` under the `"weibull"` (default),
  `"lognormal"`, or `"loglogistic"` family. Re-exported via `mltpy.Survreg`
  and R-validated against `tram::Survreg`.
- `Lehmann` — proportional reverse-time hazards model for right-censored data
  (the dual of `Coxph`), using the new `"max_extreme_value"` base distribution
  (standard Gumbel) to realise `-log F(t|x) = h(t) + x'β`. Re-exported via
  `mltpy.Lehmann`.
- `"max_extreme_value"` base distribution (standard / right Gumbel) — the
  reverse-time-hazards link used by `Lehmann`.
- Additional basis families: `OneHotBasis`, `InterceptBasis` (non-negative
  partition-of-unity x-bases for stratified / interaction terms),
  `PolynomialBasis`, `LegendreBasis`, and `LogBasis`. All re-exported from
  `mltpy`.
- Profile-likelihood confidence intervals — `confint(level, parm, type="profile")`
  inverts the χ²₁ likelihood-ratio test by refitting under
  `OptimizerConfig.fixed_params` and brent-q'ing the bracket. The appropriate
  diagnostic when a Bernstein coefficient sits on the monotonicity boundary,
  where Wald widths can be 3–5× too wide. Worked comparison (all three CI
  flavours) at `docs/examples/06_profile_likelihood.ipynb`.
- `wald_test(R, r, vcov, regularize)` for linear restrictions `Rθ = r`,
  returning a `WaldTestResult` dataclass (`statistic`, `df`, `p_value`,
  `vcov_type`). Uses either the inverse-information or the HC0 sandwich
  variance. Re-exported via `mltpy.WaldTestResult`.
- HC0 sandwich standard errors — `sandwich_se()` and `sandwich_vcov()` on
  `ConditionalTransformationModel`.
- `OptimizerConfig.fixed_params` — pin a subset of parameters to fixed values
  during the fit (the mechanism behind profile-likelihood CIs).

### Changed

- Minimum Python version raised from 3.11 to 3.12. `requires-python`,
  the package classifiers, the CI test matrix, the mypy target, and the
  README/CONTRIBUTING requirement statements are now all consistently on
  3.12 (previously the project mixed 3.10/3.11/3.12 across these files).
- `vcov()` and `standard_errors()` gained a `regularize` parameter
  (`'active'` default, also `'auglag'` or `None`). When the observed-information
  Hessian is singular — which happens whenever a monotonicity constraint is
  active at the MLE (`theta[i+1] == theta[i]`) — the default now recovers a
  usable variance via the **active-set-constrained (bordered-KKT) covariance**
  (the top-left block of `inv([[H, Aᵀ_active], [A_active, 0]])`, with a `pinv`
  fallback) instead of raising `RuntimeError`. This is the exact ρ→∞ limit of a
  penalty-augmented Hessian and is independent of the optimiser's final penalty
  `ρ`. Pass `regularize=None` to restore the old raise-on-singular diagnostic
  (#82).

### Performance

- Bernstein design-matrix caching — `basis._bernstein_matrix` is now memoised on
  the byte content of the (normalised) evaluation points and the basis degree.
  The matrix depends only on `y` and the order, never on the coefficients `θ`,
  yet was previously recomputed on every one of the ~hundreds–thousands of
  likelihood/gradient evaluations per fit (≈ 75 % of fit time in profiling).
  Caching it once per fit — the Python analogue of R `mlt` precomputing the
  model matrix — together with the augmented-Lagrangian changes below makes
  `fit()` roughly **10–45× faster** across the benchmark grid; large-`n` cells
  (n=5000) are now **faster than R `mlt`** (geometric-mean 0.90× R's speed
  overall, up from ~30–50× slower). See `benchmarks/results/benchmark_report.md`.
- Augmented Lagrangian now stops early once converged instead of always running
  its full outer-iteration budget (typically ~8–15 outer iterations instead of
  the 50-iteration cap on degenerate active sets).

### Fixed

- Augmented-Lagrangian penalty inflation — the PHR outer loop grew the penalty
  `ρ` toward `rho_max` (1e8) even after the constraints were already satisfied,
  because the shrink test fires on a tiny-vs-tinier residual. The resulting
  ill-conditioning stalled the inner L-BFGS-B solve and *degraded* an
  already-good iterate (KKT residual climbing back from ~1e-5 to ~1e-2). `ρ` is
  now frozen once the iterate is feasible (`feasibility ≤ feas_tol`).
- Spurious convergence failures on degenerate active sets — on stacked
  monotonicity boundaries the augmented-Lagrangian stationarity floors at ~1e-5,
  above `outer_tol`, so fits reported `converged=False` (and burned all 50 outer
  iterations) even though `θ` had stopped moving and matched the reference fit to
  many decimals. The solver now also accepts the `alabama`-style
  feasible-and-stalled convergence point (feasible **and** `‖Δθ‖∞` below
  tolerance between outer iterations), via new `AugLagOptions.feas_tol` /
  `theta_tol`, and returns the best-KKT iterate seen. Every benchmark cell now
  converges 10/10 (previously several at 2–9/10).

## [0.3.0] — 2026-05-17

### Added

- tram convenience layer — `BoxCox`, `Coxph`, `Colr` as thin subclasses of
  `MLT` with hard-coded censoring and base distribution plus domain-specific
  methods (`fitted_transformation`, `survival`, `hazard`) (`tram.py`)
- `"min_extreme_value"` base distribution (reversed Gumbel / standard minimum
  extreme value) — the link that realises the Cox proportional hazards model
  `log[-log S(t)] = h(t)`; `Coxph` now uses it by default
- Systematic validation harness comparing mltpy output against R `mlt`
  reference runs, with XFAIL/XPASS tracking (`validation/`)
- Gradient verification suite — 79 tests across censoring types, base
  distributions, θ positions, and covariate modes, including narrow-interval
  Taylor-fallback and converged-optimum sanity checks
  (`tests/test_gradient_verification.py`)
- Reproducible runtime benchmark vs. R `mlt` — Python and R driver scripts
  consuming a shared seeded dataset, median + IQR per cell across the grid
  `n × order × censoring`, and an auto-generated markdown report with
  environment metadata (`benchmarks/`, `make benchmark`)
- Sphinx documentation with three executed vignettes: BoxCox regression,
  right-censored survival analysis (vs Kaplan–Meier), and heteroscedastic
  regression with covariates (`docs/`)
- GitHub Actions CI/CD pipeline — lint (ruff), type check (mypy strict),
  tests with coverage gate, and documentation build (`.github/workflows/`)
- Optional dependency extras: `[plots]` (matplotlib), `[examples]` (matplotlib,
  pandas, lifelines, jupyter, ipykernel), `[docs]` (Sphinx + theme + nbsphinx)
- `base_distribution` parameter threaded through `CTM.__init__`, `MLT.__init__`,
  `fit()`, `optimize()`, `score()`, and `log_likelihood()`
- `Lm` class — `_TramModel` subclass fixing `order=1`, normal base, and
  uncensored data; exposes `sigma_`, `intercept_`, `coef_`, and
  `fitted_transformation(y)`. Re-exported via `mltpy.Lm`.
  R-validated against `tram::Lm` and `lm()` for both the intercept-only and
  single-covariate cases (`tram.py`, `reference/lm_*`, `tests/test_tram.py`)
- `Polr` (proportional-odds ordinal regression) — subclass of
  `ConditionalTransformationModel` that defers basis construction until
  `fit()` (the response level count `K` is only known then). Uses
  `OrdinalBasis(K)` (degenerate one-hot cutpoint basis) and interval
  censoring; exposes `predict_proba` / `predict_class`. Sign convention:
  mltpy parameterises `h + X·β`, so `Polr.coef_` is the negative of R
  `tram::Polr`'s `beta`.
- PHR augmented Lagrangian solver (`_auglag.py`: `auglag_minimize`,
  `AugLagOptions`, `AugLagResult`) — mirrors R `mlt`'s `alabama::auglag` and
  is now the default `OptimizerConfig.solver`. `OptimizationResult` gains
  `n_outer_iter` and `kkt_residual` (both `None` for legacy solvers).
  `"slsqp"` and `"trust-constr"` remain available as opt-in alternatives.
- Analytical observed information / variance–covariance machinery:
  new private `_d2_logpdf` and per-censoring `_hess_*` / `_scores_*` in
  `likelihood.py`; public top-level `hessian()` and `score_matrix()`;
  eager Hessian computation in `fit()`; new model methods `vcov()`,
  `estfun()` / `score_contributions()`, and `standard_errors()`.
  `_TramModel.summary()` now emits a Wald coefficient table for β.
  R-validated against `vcov(as.mlt(fit))` and `sandwich::estfun(fit)` for
  BoxCox / Colr / Coxph fits (`likelihood.py`, `model.py`, `tram.py`,
  `reference/vcov_*`, `tests/test_vcov.py`)
- Wald confidence intervals (`confint(level, parm)`) and pointwise
  delta-method confidence bands (`confband(y_grid, X, level, what)`) on
  `ConditionalTransformationModel`. `confband` supports
  `what ∈ {trafo, distribution, survivor, density, hazard}` — the Wald
  interval is computed on the appropriate linear-predictor scale (`h` for
  the first three; `log f(h) + log h'` with an optional `− log S(h)` term
  for density / hazard) and back-transformed so probability bands stay in
  `[0, 1]` and density / hazard bands stay positive.
  R-validated via hand-computed delta-method bands on a baseline MLT fit
  plus Wald CIs for BoxCox / Colr / Coxph (`model.py`,
  `reference/confint_*`, `reference/confband_baseline_*`,
  `tests/test_confidence.py`)
- `residuals(type=...)` method on `ConditionalTransformationModel` —
  per-observation diagnostics mirroring R `mlt::residuals`. Three types:
  `"score"` (default; ∂(-ℓ_i)/∂α at α=0 for an artificial intercept added
  to `h(y|x)` — sign matches R `mlt::residuals`), `"cox-snell"`
  (`-log S(y_i|x_i)`, ~Exp(1) under correct model), and `"deviance"`
  (closed form on Cox-Snell, ~N(0,1) under correct model). All censoring
  types (none, left, right, interval) and base distributions are supported;
  the score residual reuses a new public `intercept_score()` helper in
  `likelihood.py`. Cox-Snell evaluates at the observed point regardless of
  censoring (lower for right-cens, upper for left-cens, midpoint for
  interval-cens). R-validated against `residuals(fit)` and
  `-log(predict(fit, type="survivor"))` for BoxCox / Colr / Coxph fits
  (`mltpy/model.py`, `mltpy/likelihood.py`, `reference/residuals_*`,
  `tests/test_model.py::TestResiduals*`)
- Observation weights and offset support across the full model pipeline
  (`fit`, `predict`, `score`, `confband`, `residuals`, `estfun`):
  - `fit(y, X=None, weights=None, offset=None)` — weighted log-likelihood
    `Σ w_i·ℓ_i`; offset adds a per-observation constant to `h(y|x)` before
    all distribution calls. Weights and offset are stored as `weights_` /
    `offset_` and snapshotted as `_weights_train_` / `_offset_train_` for
    later use by `residuals()`.
  - `predict(..., offset_new=None)` — offset shifts `h` at prediction time.
  - `score(..., weights=None, offset=None)` — evaluates the weighted LL at
    any (y, X) pair.
  - `confband(..., offset=None)` — offset shifts `h` before the delta-method
    band is computed; the Jacobian is unaffected (offset is constant in θ).
  - `Coxph.survival(y, X, offset=None)` and `Coxph.hazard(y, X, offset=None)`.
  - New public helper `_validate_weights_offset(weights, offset, n)` in
    `likelihood.py` — raises `ValueError` for wrong shapes, negative weights,
    or non-finite values.
  - R reference generation extended with weighted BoxCox / Colr / Coxph fits
    (`reference/generate_reference.R`), producing `weights_<model>_*.txt`
    files.
  - Full test coverage in `tests/test_weights_offset.py` (41 tests): input
    validation, identity (`weights=ones ≡ no weights`, `offset=zeros ≡ no
    offset`), uniform-doubling invariance, replication invariance,
    offset-shifts-trafo, quantile-with-offset, R-parity (skipped until R
    files are generated).

### Changed

- `Coxph` default base distribution: `"normal"` → `"min_extreme_value"`
  (fixes validation case 06; the previous default did not realise the
  proportional hazards link)
- Minimum Python version raised from 3.10 to 3.11; CI matrix is 3.11 / 3.12
- Default optimizer changed from SLSQP/trust-constr to the new PHR augmented
  Lagrangian (`OptimizerConfig.solver = "auglag"`) for closer parity with
  R `mlt`'s `alabama::auglag`. `OptimizerConfig.max_iter` and `.tol` now
  apply only to the SLSQP/trust-constr paths; auglag has its own outer/inner
  budgets via `AugLagOptions`.
- Right-censored quantile prediction now follows R `mlt::qmlt` semantics:
  quantiles are obtained by inverting a fixed CDF grid (`K=50`) via cubic
  interpolation, with saturation to grid boundaries when targets fall
  outside the finite inversion range. This removes Coxph quantile
  mismatches caused by strict support-bracket root clipping in the previous
  implementation.
- GitHub Actions workflows are temporarily deactivated while the repository
  is private. Workflow files were moved from `.github/workflows/` to
  `.github/workflows-disabled/`. Move them back to re-enable Actions.

### Fixed

- Drop unused `scipy.stats` imports in `model.py` flagged by Ruff F401
- Interval-censored log-likelihood length-mismatch branch now records an
  explicit failure with actual vs expected lengths instead of relying on
  `np.isnan` as an escape hatch

## [0.1.0] — 2026-04-05

### Added

- `CensoredData`, `CensoringType`, `NumericVariable`, `OrderedVariable`, and
  `SurvivalVariable` data types (`variables.py`)
- `BernsteinBasis` with analytical first and second derivative and integral
  (`basis.py`)
- `MonotonicityConstraint` and `BoundaryConstraint`; `build_constraints()`
  helper supporting both SLSQP and trust-constr solvers (`constraints.py`)
- Log-likelihood with analytical gradients for exact, right-censored,
  left-censored, and interval-censored data (`likelihood.py`)
- `optimize()` with SLSQP/trust-constr solver, restart mechanism, and
  `OptimizerConfig` / `OptimizationResult` dataclasses (`optimizer.py`)
- `ConditionalTransformationModel` and `MLT` with scikit-learn-compatible
  `fit` / `predict` / `score` / `simulate` API (`model.py`)
- 211 tests across 6 modules; Hypothesis property-based tests for
  mathematical invariants
