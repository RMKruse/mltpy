# Ticket drafts for v0.7.0

Filed on 2027-01-01 in the milestone v0.7.0. **The issues are the current text; the drafts below are
kept as the record.** T4, T23 and T29 are not filed: they wait for the licence discussion and for
decision 12 in the [README](README.md).

| Draft | Issue | Draft | Issue | Draft | Issue |
|---|---|---|---|---|---|
| T1 | #337 | T2 | #338 | T3 | #339 |
| T5 | #340 | T6 | #119 | T7 | #121 |
| T8 | #342 | T9 | #343 | T10 | #344 |
| T11 | #345 | T12 | #346 | T13 | #351 |
| T14 | #347 | T15 | #348 | T16 | #349 |
| T17 | #350 | T18 | #352 | T19 | #353 |
| T20 | #354 | T21 | #355 | T22 | #356 |
| T24 | #357 | T25 | #358 | T26 | #359 |
| T27 | #360 | T28 | #341 | | |

Decided on 2027-01-01: the recommendations in T10, T14, T15 and T19, and a flat index for pins in T17.
T28 still needs criteria agreed with the maintainer.

"Blocked by" below uses the draft names. Evidence sits in the report named in brackets (`01` to `11` in
this folder). **decide** = needs the maintainer first; **build** = ready once its blockers are closed.

## Wave 0: repairs and foundations (independent of each other)

### T1. A fit without a maximum must not be `verified` (build; M) [08 D1, D2; 02 §2.3]

`Coxph` with no event in one arm returns β ≈ −34 with `converged=True`, verdict
`verified`, no warning. A one-hot stratum with one exact row returns coefficients
near ±3·10⁷, also `verified`. First-order conditions cannot see this.

- Decided 2027-01-01: such a fit reports `converged=False`, a verdict of its own and a
  warning. New ADR.
- Still to settle in the ADR: whether a level without data raises, as in R, or is reported
  the same way.
- Build a linear program that looks for a direction in the feasible cone along which no
  row's likelihood falls and one rises. Drop zero-weight rows first and scale the gain
  threshold with y. Exact for log-concave bases without truncation or scaling; state clearly
  that Cauchy, truncated and scaled fits are not covered [10 M1].
- Not solved by this: near-ties, where a maximum exists and a `verified` trust-constr point was 8
  nats short.

Done when: the two examples above, separated strata, tied strata and censored-only
strata are flagged on both layouts and all solvers; the existing corpus shows no new
flag on fits with a maximum; `n_free_params_`, AIC and BIC no longer count
coefficients of a level without data.

### T2. Exponential interactions: standard errors come from the ridge (build; S for one-hot) [08 D3]

Every observation writes the same support row, so the active rows are rank deficient
and `vcov()` falls to R's ridge (all SEs about `1000/√(order + 1)`, 378 at the default order). Merge identical support
rows and add their multipliers.

Done when: one-hot interaction SEs equal the per-level shift fits. Bernstein x-bases
and shift fits with covariates stay on the ridge; ADR 0014 records why.

### T3. Small defects found on the way (build; S)

- `plot()` always raises on shift models with covariates, although the docstring says
  covariates are ignored (`model.py:3944`) [08 D4].
- Errors about `x` name `y` [08 D5].
- SciPy `delta_grad` warnings reach the user on Laplace interactions [08 D6].
- `score()` on new data raises "returned nan" where the density is zero [06 §2.5].
- `anova()` cites `anova.mlt`, which mlt 1.8-4 does not have [01 §2.4].
- The `vcov()` docstring says `regularize="auglag"` inflates standard errors and widens intervals
  (`model.py:2103`). For a positive definite Hessian it narrows them: in six fits no standard error
  grew, and the smallest ratio to the default was 0.15 to 0.19 [05 §2.1, checked again here].
- ADR 0003 (line 403) and #121 say R refuses scaled bands. It does not: after `as.mlt()`, 9 of 11
  scaled `tram` fits return a wrong band without warning, as scaled `mlt()` fits do [10 R2].
- `OptimizerConfig(solver="SLSQP")` is accepted and then silently ignores `tol`; `None` and
  `"COBYLA"` run too. Validate the name [10 M1].

### T4. Replace the translated R spline code (decide, then build; S) [07 §4]

`_spline.py` contains translations of GPL code from R's `stats`; mltpy is MIT. A
SciPy-based version matches R's stored output to 2.2e-16.

- Decide: rewrite, ask the authors, or license mltpy under the GPL. Deferred on 2027-01-01 to a
  separate discussion; do not start before it.
- If rewriting: `_fmm`, `_hyman_filter`, `_spl_coef_conv`, `spline_eval`, and
  `model._qmlt_inverse_curve` from a written specification by someone who has not just
  read the R code; restate the one bit-identity test; remove the copied R source in
  `reference/generate_reference.R:3748` and `research/exp-scaling-r-route/probe.Rout`.

Must close before the first PyPI upload.

### T5. Move the R reference to mlt 1.9-0, tram 1.4-8, basefun 1.2-7 (build; S; before T6 and T7) [09 §2.1–2.2]

No number moves: 1,197 regenerated files are numerically identical under both versions, and
default coefficients are bit-identical on 123 data sets.

- Repair `generate_reference.R`, which stops today under either version: `b <-` hides
  `basefun::b` (4 places), and 6 `optim = list(...)` calls lack the new `gradtol`.
- Add a helper that fits interaction references with `mltoptim()["activeset_nlminb"]` and keeps
  only fits that pass the gate (decided 2027-01-01). Say so in CLAUDE.md, principle 2. R's default is too far from the maximum for `rtol=1e-6`.
- Record the R package versions in `validation/`.

### T28. Re-measure polishing every SciPy attempt, and a wider auglag fallback (decide; S–M) [09 §2.4]

Corrected on 2027-01-01: the first draft called this a build ticket and missed that both ideas had been
rejected. ADR 0012 (#258) measured the polish on every trust-constr attempt: no gain above 6.9e-10 at
×1.8 to ×2.1 the cost for n = 10⁴; #264 left SLSQP attempts unpolished for want of a witness; ADR 0016
rejected a fallback for every unverified auglag fit "for now". New evidence: on this corpus the polish
removes all 12 flat gaps, and the other solvers verified better points in all 3 failures. Measure again
with criteria agreed first.

## Wave 1: diagnostics and bands on exact-data interactions

### T6. `residuals()` on `InteractionBasis` (= #119; build; S) [01, 08]

As ticketed, with three changes: compare with R at R's θ, not at each package's own
optimum (they differ by up to 1.8e-5); read h through `FittedTransformation`, so that
T14 and T15 need no second version; the task "update ADR 0001's out-of-scope list" moves
to ADR 0003, where that list is.

### T7. Pointwise `confband()` on `InteractionBasis` (= #121; build; S) [01, 08]

Warn in the docs that density and hazard bands depend on the order, with a recipe: refit at a
higher order and compare (05 §2.6: coverage 0.56 at order 6, 0.98 at order 10).

As ticketed, with `what="cumhazard"` added on both layouts (R has it). R's estimate and
SE are the reference on unscaled fits. Scaled fits are checked internally; correct the
ticket's statement about R (T3).

### T8. Quantile residuals and PIT (build; S; blocked by T6) [06 §2.1]

`residuals(type="quantile")` = Φ⁻¹(F(y|x)), computed on the smaller tail, exact rows.
Document the plot against covariates and warn against a textbook KS test on the fitted
sample: it rejected the correct model never and a model without `x` in 5 % of samples.

Done when: `r = h` for the normal base; `−log(1 − Φ(r))` equals the Cox-Snell residual
for every base.

### T9. `fitted_transformation(y, x)` on interactions, `plot()` for scaled ones (build; S) [08 j; 01]

## Wave 2: simultaneous bands

### T10. Simultaneous bands on both layouts (decide, then build; M; blocked by T7 on interactions) [01 §2.2, 08 c, 06 §2.3]

`confband(simultaneous=True)`. Critical value from the radial-spherical integral with a
fixed seed, numpy and scipy only. Cut eigenvalues at 1e-6 relative; with 1e-12 a nearly singular
case is 30 times noisier [10 M6]. Keep it a separate kernel.

- Decide: pointwise stays the default (recommended), unlike R.

Done when: band ends match R at `rtol=1e-6` with R's critical value passed in; the
critical value matches a high-precision R fixture at `atol=1.5e-3`; `level` works (R
ignores it).

### T11. Band for the contrast of two profiles (build; S; blocked by T10) [06 §2.3]

Simultaneous band for `h(y|x₁) − h(y|x₀)`. It answers the main question of an
interaction model: does the effect of `x` depend on `y`? Reference: `multcomp::glht`.

### T12. Quantile band by inverting the simultaneous band (build; S; blocked by T10) [06 §2.3]

### T13. Coverage study (build; S–M; blocked by T10, T17) [01, 06]

A published table: pointwise, simultaneous, contrast, profile and γ intervals, with and
without active monotonicity rows, at three sample sizes. No theory covers the case with
active rows, so the table is the evidence. It also decides T24.

## Wave 3: the data and models that R users expect

### T14. Censored and ordinal rows on interactions (build; L, several slices) [02 §2.3, 08 d]

Bind `a(y) ⊗ b(x)` to its rows and give it to the shift path's kernels, so that one
design serves both layouts.

- Decide: exact interaction fits may change at rounding level (about 1e-15).
- Slices: (1) shared design, exact data, no behaviour change beyond rounding;
  (2) right-censored; (3) left and interval; (4) ordinal, with `Polr(interacting=)`;
  (5) residuals and bands for censored rows; (6) exponential walls (ADR 0016).

Done when: log-likelihood, score and Hessian match R at R's θ; one-hot fits equal the
sum of per-stratum shift fits; the independent oracle covers censored interaction rows.
Blocked by T1: strata without events are common in survival data.

### T15. Interaction plus shift block, `y | s ~ x` (decide, then build; L; blocked by T14 slice 1) [02 §2.4, 04, 08 i]

Layout `[vec_C(Θ) | β | γ]`. Without it a stratified Cox model has no treatment effect;
6 of the 8 strata models in the tram vignette need it.

- Decide: the call (recommended: a `shifting=` keyword wherever `scaling=` is accepted, as in
  R's `ctm`), and what happens to a shift column in the span of `b(x)` (recommended:
  `ValueError`). New ADR.

Done when: the six real-data models of report 02 match R; `beta_` works on this layout;
only `_transformation.py` splits θ.

### T16. `censoring=` on `Coxph`, `Survreg`, `Colr`, `Lehmann`, `Lm` (build; S) [04 §2.4]

The engine already fits interval-censored data for these; the wrappers cannot ask for it.

### T17. Pins, `theta_start` and profile intervals on interactions (build; M) [02 §2.6, 08 f, g]

`fixed_params` first, then `confint(type="profile")`. ADR 0010 restated per column of Θ.
Decide the index form (flat, or a pair `(k, j)`).

Done when: pinned fits match R's `fixed=`; one-hot profile intervals equal the
per-stratum ones; γ and β intervals match `profile.tram`.

### T18. Truncated interactions (build; M; blocked by T14, T1) [02 §2.5, 08 e]

Needs R's data-driven start: from today's linear start 57 of 75 joint auglag fits miss
the best maximum, from R's start 3. A finite maximum may not exist. **First item to drop.**

## Wave 4: tests and effect measures

### T19. PI (AUC) and ROC between two covariate profiles (decide, then build; M) [03 §2.5–2.6]

For every fitted model, interaction and scaled fits included, where tram stops. PI with a
delta-method interval; OVL, TV and L1 with an interval for constant shifts only.

- Decide: probability mass outside the support. PI needs no extrapolation: adding
  `(1 − F_n(b))·F_r(b)` closes the gap [10 M7]. For OVL, TV and L1, report the missing mass.

### T20. `score_test` for shift and scale terms (build; S–M) [03 §2.1]

Validate the formula at R's constrained coefficients and the whole at 1e-4. One-sided
p-values follow the direction of `beta_`. Scaled models: own oracle, not R.

### T21. Document what `anova()` can and cannot say (build; S) [03 §2.7]

The test "is the interaction needed?" is conservative at the default order, because a
monotonicity row binds in most fits (it rejects about 1 % at a nominal 5 %). Point to T11. Say what intervals mean when rows bind, cite
Ma et al. (2022) for the active-set covariance (ADR 0014 cites no precedent), and offer the
active rows as a result attribute, not a warning. Show `scipy.stats.permutation_test` on score
residuals as the permutation test [05 §2.1, §2.3].

## Wave 5: what a JOSS paper needs from the repository

### T22. Community files (build; S) [07 §2.4]
CONTRIBUTING (dead clone URL, module count), SECURITY, code of conduct with contact and
attribution, a support statement, issue templates.

### T23. PyPI release (decide; S; blocked by T4) [07]
README says `pip install mltpy`; PyPI has no such package. Moves the release out of the
v1.0.0 milestone, whose text still says `pip install pymlt`; that name belongs to another project.

### T24. Lift "experimental" from scaling with interactions (build; S; blocked by T6, T7, T13, T17) [08 m]

### T25. Real-data notebook on an interaction model (build; M; blocked by T10, T14, T15) [07]
Check the licence of the data set first: most R example data comes inside GPL packages.

### T26. Current benchmarks and a parity page (build; S–M; blocked by T5) [07, 09]
Versions, how to run `validation/`, known deviations, and the convergence comparison with R:
the corpus of report 09 with more seeds, a quiet machine, the independent checker, and R's
`activeset_nlminb` beside R's default.

### T27. CI on Python 3.13, 3.14 and the lowest supported numpy and scipy (build; S–M) [07]

### T29. Move `research/` out of the main repository (decide; S) [11 J2]
About 80 % of all lines ever inserted date from 1 to 3 November 2026 and sit in `research/`; the JOSS
bot reports such concentrations, and a submission with 42 % got a warning. 16 files in `docs/`, 11 in `tests/`,
one in `reference/` and CLAUDE.md refer to `research/` and need a new target. History stays as it is.
