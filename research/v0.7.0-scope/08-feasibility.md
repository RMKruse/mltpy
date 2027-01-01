# 08 Feasibility: what each v0.7.0 candidate costs in the code at HEAD (9d19150)

> **Corrected by the independent check** ([report 10](10-verification-code.md)). D1: the linear program is exact only for log-concave bases (not Cauchy), without truncation or scaling, with zero-weight rows dropped and a gain threshold relative to the scale of y; it does not solve near-ties (M1). D3: the ridge-made standard errors have size `1000/√(order + 1)`, not "450 to 1000" (M2). (k2): the rejection rates are for response order 3; at the default order 6 the test is not usable (M8).

## 1. Summary

1. `residuals()` (#119), pointwise `confband()` (#121) and `what="cumhazard"` are small. #320 already returns h, h' and their Jacobians on interactions. Prototypes match R.
2. Simultaneous bands need SciPy only: critical values within 0.0014 of R's, coverage 0.964 for a nominal 0.95.
3. Censoring, truncation and a shift block β are one design change, not three: the shift path's kernels run unchanged on a "row-bound" basis. Seven R models agree in log-likelihood at R's θ to 4e-13.
4. The hard part of the shift block is the API, since `X` already carries the x-basis covariate.
5. Pins, `theta_start` and profile intervals work with auglag's existing equality rows. One-hot profile intervals equal the per-stratum ones to 3e-14.
6. Exponential base with scaling needs no nonlinear rows without offset and β.
7. Interaction fits are reliable where an MLE exists: 240 of 240 `verified`, and the three solvers agree.
8. **Main gap: `verified` does not mean that an MLE exists.** Strata with one distinct value or no events diverge and still pass, silently; so do shift Cox fits. A linear program detects it in about 1 to 20 ms.
9. **Exponential interactions report useless standard errors** (all near 500; the separate stratum fits give 0 to 2.8). This limits (b) and (c) for that base.
10. `plot()` raises on every shift model with covariates (defect).

## 2. Findings

Probes are in `probes/08-*`; outputs are saved next to them as `*.out`. mltpy lines are at HEAD. "Prototype" means probe code that patches or calls HEAD internals; no library file was changed. Effort: S = one ticket, no new ADR; M = a few tickets or an ADR amendment; L = a new ADR and several tickets.

### 2.1 Tickets #118, #119, #120, #121, #127

- **#119 and #121, "Today":** still true. `residuals()` (`model.py:2364`) and `confband()` (`model.py:3551`) raise `NotImplementedError`, scaled and unscaled (08-01).
- **#118 is delivered:** the observed information is closed form (`likelihood.py`, `_InteractionDesign.hessian`), so confband's variance needs nothing new.
- **#120 is closed, but its helper `_confband_eta_jac` does not exist at HEAD.** #319, #320 and #323 replaced it: `InteractionTransformation.evaluate(jacobian=True)` (`_transformation.py:949`) and `_covariance.delta_method_variance`.
- **#127 is a decision** (cover scaled fits), recorded in ADR 0003's amendment. It shipped no residuals or bands.
- **Outdated in the tickets:** #121's route through `evaluate_with_derivative`. The task "update ADR 0001's out-of-scope list" has no target: ADR 0001 only excludes grid-based monotonicity (line 175). The censoring exclusion is in ADR 0003 (lines 165 to 172 and 354 onwards).

### 2.2 Candidates

**(a) `residuals()` on interactions (#119). S.**
- Change: `model.py:2304-2430`. Score: minus the row sums of `score_rows` over one y-row block, or `_exact_neg_score`. Cox-Snell and deviance: `_interaction_transformation()` in place of `_shift_transformation()`.
- Evidence (08-03): score residuals equal R's at R's θ to 3e-15 for three links, `what="scaling"` too. At each package's own fit they differ by up to 1.8e-5, so R parity tests must evaluate at R's θ.
- Scaled fits: the residuals do not sum to zero (−2.45 in the probe). That is correct, since the intercept sits inside the scale (#127).
- Tests: new R reference; `test_model_inference_transformation.py`, `test_scaling_inference.py`.
- Hard part: none. Smallest slice: all three types, exact data.

**(b) `confband()` on interactions (#121). S.**
- Change: `model.py:3430-3732`: X and X_scale validation, then the interaction transformation. The variance line already takes any `J`.
- Evidence (08-03): pointwise trafo bands agree with R at 5.6e-5 or better (R's looser convergence); analytic and finite-difference Jacobians agree to 1.1e-9.
- Tests: `test_confidence.py`; `test_laplace_covariance_warning.py:182-187` excludes this pair today.
- Hard part: none for most bases. Exponential bands are meaningless until D3 is settled; Laplace keeps its covariance warning.

**(c) `what="cumhazard"` and simultaneous bands. S, then S to M.**
- cumhazard: `_VALID_CONFBAND_WHAT` (`model.py:191`) lacks it, while `predict` has it. R back-transforms the h-scale ends; the prototype agrees to 1.2e-4 relative.
- Simultaneous: critical value from `scipy.stats.multivariate_normal.cdf` with `lower_limit`: 2.5797, 2.5683, 2.5729 against R's 2.5795, 2.5669, 2.5728 (K = 20). Coverage over 500 replicates: 0.964 simultaneous; the pointwise band read as simultaneous covers 0.842 (08-10).
- Hard part: the correlation matrix is singular (rank 3 for K = 20), and the integral is randomised, so it needs a seed and a stated tolerance. mltpy's default is pointwise and R's is simultaneous: an API decision.
- Invariant touched: "`confband` builds no Jacobian of its own" stays true.

**(d) Censored data on interactions. M to L, shared with (e) and (i).**
- Today: refused in `_validate_likelihood_input` (`likelihood.py:1978`). `_CensoredDesign` (2597) has every censoring; `_InteractionDesign` (3867) has exact rows only.
- Finding: the shift kernels use the basis only through `evaluate`, `evaluate_with_derivative` and `order`. A basis bound to its rows, `a(y) ⊗ b(x_i)`, with p := p·q, reuses all of them. This would let one design replace two.
- Evidence (08-04): gradient against finite differences at most 3.3e-10 relative, Hessian 1.7e-9. Right- and interval-censored stratified fits: `verified` on all three solvers, log-likelihood within 1.4e-6 of R. R-independent check: one-hot strata equal separate shift fits to 1.2e-14 in θ.
- Tests that pin the refusal: `test_likelihood_interaction_design.py:445`, `test_tram_coxph_interacting_scaling.py:564`, and the Colr, BoxCox, Lm and Survreg counterparts. The independent oracle (`tests/_likelihood_oracle.py:543`) covers exact rows only and needs a censored extension.
- ADRs: 0003 (scope), 0005 and 0016 (exponential left and interval rows; the trust-constr fallback is shift-path only, `_walled_fit`, `optimizer.py:1341`). CLAUDE.md's "Censored designs" and "Interaction design" entries.
- Hard part: not the likelihood. It is (1) moving existing fits onto the shared design without changing them (#327's bit-for-bit comparison would need a tolerance), and (2) strata without events (2.4, D1).
- R trap: mlt 1.8-4 floors interval probabilities at `eps^(1/3)` = 6.1e-6 in its score (`loglik.R:113`). Its censored residuals are then wrong where S(h) is smaller: −0.0007 instead of 22.4 in 08-05. Parity tests must avoid such rows.
- Smallest slice: right-censored, unscaled, non-exponential.

**(e) Truncation on interactions. S after (d).**
- Refused at `likelihood.py:1968`; scaling with truncation is refused on both paths (1973).
- Evidence: on a well-posed design all three solvers verify and end 2.8e-5 above R's log-likelihood, equal to it at R's θ (08-11).
- **Caveat:** on the first design (half the rows entering at time 0) all three solvers are `rejected`. The prototype is not the cause: HEAD's shift path rejects the same stratum on its own. θ drifts to a flat, ever higher h while the log-likelihood creeps up, so the supremum seems to lie at infinity. R reports convergence 0 there, 0.44 below mltpy.
- Also: ADR 0007 and 0013 (K = 5 search, data-driven start) need an interaction version.

**(f) `fixed_params`, `lower`, `upper`. M.**
- Refused in `_reject_interaction_options` (`optimizer.py:2897`). `_linear_auglag` (3471) already takes equality rows; `FitRows.interaction` (`_rows.py:731`) pins nothing.
- Evidence (08-06): three pinned fits agree with R's `fixed=` to 3e-8 in log-likelihood, all `verified`.
- To build: squeezing per column (`_squeezed_coefficients`, `_rows.py:105`, knows one chain); a free-column split in `_interaction_scipy` (3317); start projection per column; forced ranges with exponential support rows.
- ADRs: 0010 (all decisions restated for `vec_C(Θ)`), 0001.
- Hard part: ADR 0010's exponential feasible-range rules. Naming too: a flat index into `vec_C(Θ)`, or a pair (k, j)?
- Tests: `test_optimizer.py:1634-1654`.
- Smallest slice: `fixed_params`, non-exponential.

**(g) `theta_start` and profile `confint()`. S after (f).**
- `_profile.py` is layout-free. Change `_profile_rows` (`model.py:3129`), `_profile_bounds` (3153, per column) and the refusal at `optimizer.py:2944`.
- Evidence (08-06): 10 one-hot intervals equal the per-stratum shift models' to 2.7e-14; about 20 refits each. γ on a scaled fit: [−0.188, 0.116], Wald [−0.187, 0.117].
- ADR 0019 applies as it stands. Tests: `test_confidence.py:1111`, `test_optimizer.py:220`.

**(h) Exponential base with scaled interactions. S to M without offset; L with offset or β.**
- Refused at `model.py:939` and `optimizer.py:2915`. ADR 0003, Decision 5 says the support row is nonlinear in γ. Without offset and β it is not: `g·exp(0.5·x_sγ) ≥ 0` holds exactly when `g ≥ 0`. This is ADR 0005, Decision 2's own simplification.
- Evidence (08-04): one-hot, Bernstein and intercept x-bases `verified` on all three solvers with equal log-likelihood; the intercept case equals the shift path to 1.5e-6 in θ.
- Hard part: with offset or β it needs a block version of `ScaledSupportConstraint` (`constraints.py:155`).

**(i) Interaction plus shift block β. M for the likelihood, L with the API.**
- Evidence (08-04): stratified Cox with shift, and with shift and scale: `verified` on all solvers; β and γ within 8.0e-5 of R.
- Changes: the θ layout `[vec_C(Θ) | β | γ]` in `_transformation.py` (122, 727), `_kink.py:168`, `optimizer.py`, `tram.py` (`beta_`, 125 to 178), the summary tables, and every consumer of `n_params`.
- ADRs: 0003 ("out of scope" list) and a new ADR for the layout.
- Hard part: `fit(y, X)` gives `X` to the x-basis, which takes one column. R separates `interacting=` and `shifting=`, and writes `Coxph(S | s ~ x)`.
- Value: without β a stratified Cox model cannot carry a treatment effect.

**(j) `fitted_transformation()`, `beta_`. S.**
- `fitted_transformation()` is refused at `tram.py:397`; `predict(what="trafo")` already gives the values, so it only needs an x argument.
- `beta_` (`tram.py:168`) has no meaning before (i).
- Docs drift: ADR 0001 promises `coef_` = Θ (no such attribute); ADR 0003 says `gamma_` is `None` without scaling (it raises).

**(k) Score test. S on the shift path; S to M for a shift-against-interaction test.**
- Shift path: HEAD's `fixed_params`, `estfun()` and `hessian_` suffice. Z = −5.43749 against R's `score_test` 5.43744 (opposite sign; 08-06). Stratified, on the prototype design: −5.55075 against 5.55070.
- **New, and needs no pin:** a shift fit is a point inside the interaction model (`Θ[k,j] = θ_k + β·j/q`), so the score there tests "shift effect only" against the full interaction. In 400 replicates the 5% test rejects 2.8% (normal) and 5.1% (logistic) under H0; power equals the likelihood ratio test's within 0.006 (08-10).
- Hard part: the χ² law fails when monotonicity constraints are active. The probe leaves such fits out (1 to 12 of 400); the library needs a rule.
- R's confidence interval by inversion needs (f) on interactions.

**(l) Diagnostic plots, PIT and quantile residuals. S.**
- PIT works today through `predict(what="distribution")`. On correct models it is uniform within x-regions; a misspecified shift model fails there (p ≤ 0.008) while passing overall (08-10).
- R's `plot.tram` has QQ-PIT and refuses censored data (`plot.R:21-24`); a censored version is new.
- Hard part: censored rows need randomised or interval PIT, hence a seed.

**(m) Lift "experimental" from scaling with interaction. S (docs and one warning).**
- `model.py:1384`, ADR 0003, Decision 7; tests `test_interaction_scaling.py:191`. R also warns.
- Evidence so far: scaled bs×bs and one-hot fits all `verified`, solvers agree, and 4 seeds × 10 starts found no second optimum (08-07, 08-08). That covers two designs at n = 200 only.
- Needs first: (a), (b), γ profile intervals (g), and coverage of γ intervals (not measured).

### 2.3 Reliability audit (08-07, 08-08)

261 fits: 13 designs, 7 links, 3 solvers, seed 0. Each point was also judged by the test suite's independent checker and oracle.

| Solver | verified | oracle accepts | median time |
|---|---|---|---|
| auglag | 86/87 | 86 | 0.04 s |
| trust-constr | 86/87 | 83 | 0.04 s |
| slsqp | 81/84 (3 more raised) | 80 | 0.01 s |

- All 8 failures are the stratum with one observation, where no MLE exists (D1). The other 240 fits are all `verified`, and the solvers' log-likelihoods agree to 3e-7.
- Four Laplace fits are `verified` by the library but not accepted by the checker, whose smooth test does not apply near a kink (smallest |h| 1e-4 to 1e-3). Their log-likelihoods equal auglag's kink-certified fits to 3e-11 at a different θ, so the Laplace maximum looks flat rather than missed. I found no wrong fit.
- Invariance: units of y (×1e-3, ×1e3), row order and x → 1−x change nothing beyond 1e-11.
- One-hot strata equal separate fits in θ, `vcov`, sandwich and Wald intervals (4e-10 or better).
- Wald coverage of h(y|x), 200 replicates: 0.94 to 0.97 at five points.
- `vcov()`: R's ridge and its warning on every exponential fit (D3), every Laplace fit, and most fits with unidentified coefficients. It refuses on all 12 scaled Laplace fits. No other base was refused.

### 2.4 Defects and gaps

**D1. `verified` on likelihoods without a maximum. High.**
```python
y = np.r_[np.random.default_rng(0).normal(size=50), 0.3]; s = np.r_[np.zeros(50), 1.0]
m = ConditionalTransformationModel(InteractionBasis(BernsteinBasis(4, (-3.5, 3.5)), OneHotBasis(2)),
                                   optimizer_config=OptimizerConfig(random_state=0)).fit(y, X=s)
m.result_.verification["verdict"], m.Theta_[:, 1]   # 'verified', values near ±3e7, no warning
```
- Cause: with one distinct exact value, h' can grow without bound at h = 0. The gradient tends to zero, so a first-order gate passes. In this example auglag stops at −50.55 and trust-constr at −55.11, both `verified`.
- Also at HEAD on the shift path: `Coxph` with no event in the treated arm gives `verified`, β = −35.1; with no event at all, `verified`. Neither warns (08-09).
- It grows with (d): strata without events are common in survival data.
- R is silent too: convergence 0, coefficients near ±58 (08-08).
- Remedy, prototyped in 08-09: for log-concave bases without truncation, a HiGHS program looks for a direction that never lowers any row's likelihood and raises one. It classified all 13 designs, the tied samples and the 4 censored cases as expected, in 1 to 20 ms. It needs no R reference and would support the paper's claim directly. The theory is standard convex analysis; I opened no source for it.

**D2. A level without data. Medium.** `OneHotBasis(3)` with levels 0 and 1 only: `verified`, no warning, and `predict()` at level 2 returns the starting values as a CDF (0.64, 0.69, 0.74). `n_free_params_` counts the 5 empty coefficients, so AIC and BIC are off. Only `vcov()` hints at it (SE 1000, ridge warning). R stops with an error. The same rank check covers it. A stratum of two observations shows a milder form: one coefficient is unidentified, and the largest SE is 3.39 from auglag but 574, ridged, from the other two solvers at the same log-likelihood (08-07).

**D3. Exponential interactions: `vcov()` is always ridged. High for that base.** (08-12)
```python
rng = np.random.default_rng(0); s = rng.integers(0, 2, 300).astype(float); y = rng.exponential(1 + s)
m = ConditionalTransformationModel(InteractionBasis(BernsteinBasis(3, (0.0, 1.05 * y.max())), OneHotBasis(2)),
                                   base_distribution="exponential").fit(y, X=s)
np.sqrt(np.diag(m.vcov()))   # all about 500; shift fits per level: 0, 0.58, 2.77, 2.77 and 0, 0.30, 0.90, 1.35
```
- θ is right (equal to the per-level fits to 6e-14) and R's ridge warning is given, but every SE, Wald interval and band comes from the ridge, not the data.
- Cause: the support row `h(a|x_i) ≥ 0` is written once per observation, so 301 rows bind at rank 3. The bordered matrix is singular and the active-set form is given up.
- Merging identical rows and adding their multipliers restores the active-set form and the per-level SEs exactly (prototype).
- That does not help a Bernstein x-basis, where the binding rows differ but have rank q, nor the shift path with covariates (SEs 500 to 1000 there too). ADR 0014's #240 amendment rejected the general null-space covariance on purpose. So this is partly a decision to revisit, not only a bug.
- R 1.8-4 is no better on such data: an infeasible θ and NaN standard errors (`08-12-r-exponential-vcov.R`; its own simulated data).

**D4. `plot()` on a shift model with covariates always raises. Medium.** `BoxCox(support=...).fit(y, X=x).plot(y)` gives `ValueError: X_new must be provided`, also with `X=`. The docstring says "covariates are ignored" (`model.py:3944`). No test covers it.

**D5. Errors about x blame y. Low.** x outside its support: "y contains values outside support [0, 1]". Two columns: "y must be 1-D". NaN in x: "no finite, feasible candidate after 4 optimisation attempts" (NaN in `X` on the shift path too).

**D6. SciPy warnings reach the user. Low.** trust-constr on a Laplace interaction emitted 42 `delta_grad == 0.0` warnings; the shift path none.

**Gap (documented and tested):** `plot()` refuses scaled models.

### 2.5 Dependency graph

- (a), (b), (j: `fitted_transformation`), (l: exact data), D1, D2, D4 to D6: none. D3: a decision on ADR 0014.
- (b) and (c) for the exponential base ← D3.
- (c) cumhazard: none on the shift path; on interactions ← (b).
- (c) simultaneous: none on the shift path; on interactions ← (b).
- Shared row-bound design (enabler): none.
- (d) ← shared design; should ship with D1's check.
- (e) ← (d).
- (i) ← shared design, API decision. Then `beta_` in (j) ← (i).
- (f): none. (g) ← (f).
- (h) without offset: none. With offset or β ← nonlinear block; β also ← (i).
- (k) shift path: none. Shift against interaction: none. β in a stratified model ← (i). Inverted intervals on interactions ← (f).
- (l) censored PIT on interactions ← (d).
- (m) ← (a), (b), (g), a coverage study.

### 2.6 What v0.8.0 (`mmlt`) needs prepared

Not probed; from the code's structure only. Margins expose h, h' and Jacobians through `FittedTransformation.evaluate` already. A shared design whose `score_rows` covers every censoring (d) would give all margins one interface. A settled θ layout (i) should come first, so that it does not change twice.

## 3. Candidates

| Candidate | What | R parity or new | Theme / JOSS value | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| (a) residuals | #119 | parity | high / medium | S: math exists | low | R at R's θ; score identity | v0.7.0 |
| (b) confband | #121 | parity | high / medium | S: Jacobian exists | low | R pointwise; FD Jacobian | v0.7.0 |
| (c1) cumhazard | band type | parity | medium / low | S | low | R | v0.7.0 |
| (c2) simultaneous bands | max-t critical value | parity | high / high | S to M: singular MVN | low | R; coverage | v0.7.0 |
| D1/D2 existence check | LP for a missing or non-unique MLE | new | high / high | M: ADR, wording, all paths | medium: more warnings | known cases; per-row math | v0.7.0 |
| (d) censored | via shared design | parity | high / high | M to L: refactor plus oracle | medium | R; per-stratum fits | v0.7.0 |
| (e) truncation | after (d) | parity | medium / medium | S | medium: ill-posed designs | R; per-stratum fits | v0.7.0 if (d) lands early |
| (i) shift block | `[Θ, β, γ]` | parity | high / high | L: API and layout | medium | R stratified Cox | v0.7.0, API decided first |
| (f) pins | on `vec_C(Θ)` | parity | medium / low | M: ADR 0010 per column | medium | R `fixed=` | v0.7.0, non-exponential |
| (g) profile CI | after (f) | new here | high / high | S | low | per-stratum fits | v0.7.0 |
| (h1) exponential + scaling, no offset | linear rows | parity unchecked | low / low | S to M | low | shift path; R to check | later, or a small extra |
| (h2) with offset or β | nonlinear block | parity unchecked | low / low | L | high | R to check | later |
| (j) accessors | `fitted_transformation(y, x)` | parity | low / low | S | low | equals `predict` | v0.7.0 |
| (k1) score test, shift | Wald alternative | parity | medium / medium | S | low | R `score_test` | v0.7.0 |
| (k2) shift against interaction | test of proportionality | new | high / high | S to M: active constraints | medium | simulation; LR test | v0.7.0 |
| (l) PIT, QQ plots | exact data first | parity, censored new | high / medium | S | low | uniformity | v0.7.0 (exact) |
| (m) drop "experimental" | warning and docs | beyond R | medium / high | S | medium: evidence thin | coverage of γ | end of v0.7.0, if coverage holds |
| D3 exponential SEs | merge duplicate support rows; decide the rest | beyond R | medium / medium | S for one-hot; M in general | medium: reopens ADR 0014 | per-stratum fits | v0.7.0 for one-hot |
| D4 to D6 fixes | plot, messages, warnings | none | low / medium | S | low | tests | v0.7.0 |

Suggested order: D3 to D6; (a), (b), (c), (j), (l); existence check; shared design, then (d), (e), (i); (f), (g); (k); (m).

## 4. Questions for the maintainer

1. Shift block: what does the call look like? For example `fit(y, X=..., interacting=...)`, or a basis that names its column. In the tram wrappers, does `X` stay the x-basis covariate?
2. Existence check: warning, or a new verdict? Should `converged` be false when no MLE exists?
3. A level without data: refuse as R does, or warn?
4. May the two likelihood designs be merged if fits agree within a tolerance, not bit for bit?
5. Bands: keep pointwise as default, or follow R's simultaneous default?
6. Pins on interactions: flat index or (k, j) pairs?
7. Exponential SEs: merge duplicate rows only, or reopen ADR 0014's rejection of the null-space covariance?
8. What evidence lifts "experimental": coverage of γ, a corpus against R, both?

## Not verified

- R parity of exponential fits with scaled interactions: only checked against mltpy's own shift path.
- That the likelihood of the rejected truncated design has no maximum: the drift suggests it, no proof.
- Censored PIT, coverage of γ and profile intervals: not measured.
- Exponential support rows together with pins on interactions: not prototyped.
- The theorem behind the existence check: no source opened.
- mlt 1.9-0 and tram 1.4-8 were not run; the installed versions are 1.8-4 and 1.4-7.
- Effort sizes are my judgement.
