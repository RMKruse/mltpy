# 02: The restrictions of `InteractionBasis`: what R does, and what lifting each one takes

mltpy at `9d19150`; R 4.6.1, mlt 1.8-4, tram 1.4-7, basefun 1.2-6. Line numbers refer to these versions.
Probes: `probes/02-*`, console output in `probes/02-*.out`. No library file was changed.

## 1. Summary

1. **R restricts nothing here.** `ctm()` combines `interacting`, `shifting` and `scaling` for every data kind. 18 of 21 probe models fit in R. The three failures are the exponential base (`logLik = -Inf`, twice) and right-censored Laplace (an R bug).
2. **mltpy's shift kernels already evaluate all of it.** With `a(y)⊗b(x)` put in place of `B(y)`, they match R at R's θ: log-likelihood to 3e-15, score to 5e-14, Hessian to 4e-14 (relative).
3. **Solvers, polish and gate run unchanged on censored and shifted interactions.** All 6 real-data models `y | s ~ x` tried are `verified` on all three solvers, within 4e-5 nats of R.
4. **The two restrictions that matter most are censoring and the missing shift block.** All 8 strata models in the tram vignette are censored or ordinal, and 6 also have a shift. mltpy can fit none of them today.
5. **Truncation is the risky one.** From today's linear start, joint auglag fits miss the best maximum in 57 of 75 designs; from R's start, in 3. Sometimes no finite MLE exists.
6. **Pins and profile intervals** are cheap in the solvers but need ADR 0010's chain rules per column.
7. **Exponential + scaling** needs only linear rows while there is no offset and no shift. auglag then needs an increment solve per column.
8. **Other x-bases:** add additive and tensor bases, never polynomials. R's own monotonicity rule is wrong for `~ u + I(u^2)`.
9. A stratum with one exact row has an unbounded likelihood, and the gate still says `verified`.

## 2. Findings

### 2.1 How the prototype works

The shift kernels reach the response basis only through `basis.order` and five evaluation sites in
`src/mltpy/likelihood.py`: 1322 and 2280 (`evaluate`), 3020, 3266 and 3600 (`evaluate_with_derivative`).
Everything below them works on arrays `(h, B, X, scaling, f, h0)`.

`02-interaction-prototype.py` gives them a basis whose values are pairs `(y_i, x_i)` and which returns
`a(y_i)⊗b(x_i)`, with `p := p·q`. The parameter vector becomes `[vec_C(Θ) | β | γ]`. ADR 0001, Decision 4
(lines 111–140) planned this reuse; the code took a separate exact-only path (`_InteractionDesign`, 3867 ff.).

Parity at R's θ, at R's optimum and at a second interior point (`02-prototype-parity.py`, 36 evaluations):

| Quantity | Reference | Largest relative error |
|---|---|---|
| log-likelihood | R `logLik(parm=)` | 2.5e-15 |
| score | R `estfun` (the *negative* score) | 4.8e-14 |
| Hessian, unscaled | R `Hessian()` | 3.1e-14 |
| gradient, all cases | complex step on `tests/_likelihood_oracle.py` primitives | 1.2e-14 |

R's `Hessian()` of a scaled model ignores `parm` (`mlt_1.8-4/R/mlt.R:561-580`), so scaled Hessians have no R reference.

The same design was then handed to the real `_InteractionProblem`, solver paths, polish and gate
(`02-prototype-fit.py`). Outside truncation, all 14 fitted cases are `verified` on auglag, SLSQP and
trust-constr. In the 13 with an R optimum mltpy is never below R (above it by 1e-9 to 7e-3 nats, and by 0.15 for the
Cauchy intervals).

### 2.2 How common these models are

| Source | Strata or interacting models | Exact data | With an extra shift |
|---|---|---|---|
| `tram.Rnw` (324, 403, 500, 753, 801, 898, 911, 944) | 8 | 0 (5 right-censored, 3 ordinal) | 6 |
| `survtram.Rnw` (1596, 1713, 2441, 2778, 2810, 2852, 2972, 2999) | 8 | 0 | 5 |
| `mlt.Rnw` in mlt.docreg 1.1-15 (1335–1891) | 14 named models | 1 (`head`, 1698) | 2 |

`Lm_BH_3`, `BC_BH_2` and `Colr_BH_1` use `Surv(cmedv, cmedv < 50)` (`tram.Rnw:298`), and `mlt.Rnw:1137` does the same,
so Boston Housing is right-censored too.

Real-data fits (`02-r-vignette-strata.R`, `02-vignette-strata.py`). The support is the data range, because mltpy
does not extrapolate beyond the support; the two Boston models otherwise follow the vignette. `Polr` uses `MASS::housing`,
since the vignette's wine data (package ordinal) is not installed.

| Model | n | R logLik | Prototype − R | Gate, 3 solvers |
|---|---|---|---|---|
| `BoxCox(y \| 0+chas ~ 12 covariates)` | 506 | −1323.997171 | +3.6e-5 | verified |
| `Colr(y \| 0+chas ~ 12 covariates)` | 506 | −1298.437030 | +1.5e-5 | verified |
| `Coxph(y \| 0+horTh ~ 1)` | 686 | −2616.776116 | +7.5e-6 | verified |
| `Coxph(y \| 0+horTh ~ age + pnodes)` | 686 | −2591.114199 | +1.2e-5 | verified |
| `Polr(Sat \| 0+Infl ~ Type + Cont)`, logit | 72 cells | −1739.021423 | +2.7e-8 | verified |
| the same, probit | 72 cells | −1738.955008 | +2.1e-9 | verified |

### 2.3 Right, left and interval censoring (ordinal responses included)

**(a) R.** Supported (`mlt_1.8-4/R/ctm.R:1-54` never looks at the data kind). n = 180, 3 strata, y-order 5
(`02-r-interaction-likelihoods.R`): right/MEV −234.90056, left/normal −295.87463, interval/logistic −246.25534,
interval/Cauchy −252.33790, right with a Bernstein x-basis −239.66584.

**(b) mltpy.** What refuses (`02-mltpy-refusals.py`):

- `likelihood._validate_likelihood_input`, 1978–1982: "InteractionBasis supports exact data only". An ordinal response
  is refused by the same line, since its rows are intervals.
- `likelihood._InteractionDesign.build` hard-codes `CensoringType.NONE` and `y.exact`; `_interaction_design` (4233)
  drops the `censoring` argument. The class has no `intercept_scores`.
- `optimizer._optimize_held` (2788 ff.) builds the design without a censoring type.
- `optimizer._InteractionProblem.build` (2158) evaluates `a(support[0])` for every base. `OrdinalBasis` has no value there and raises.
- `model.residuals()` 2364–2367 and `confband()` 3551–3554 refuse every interaction (tickets #119, #121).

What needs no change: `_polish.py`, `_convergence.py`, `_auglag.py`, `_covariance.py`. They take functions and rows only.
`_kink.laplace_kink_rows` (168) already picks the exact rows out of mixed data.

**(c) ADRs.** 0001 Decision 4 (now implemented as written). 0003 Decision 2 and its out-of-scope list. 0016 Decision 2
excludes `InteractionBasis` because it is "exact data only"; with censoring, walled exponential rows can occur. 0012: the list of BFGS fits.

**(d) Dangers.**

- *Strata without information* (`02-sparse-walls.py`, `02-r-fixed-profile.R empty`):

| Stratum c holds | R | Prototype |
|---|---|---|
| no row | all-zero columns: coefficients fixed at 0, df 12 (`mlt.R:35-42`) | `verified`; Θ[:,c] stays at the start; Hessian rank 12 of 18 |
| only right-censored rows | conv 0, coefficients −13.5 to −5.0, variances about 1e8 | `verified`, solver-dependent Θ[:,c] (−39.9 or −25.6), rank 17 |
| one exact row | conv 0, logLik −166.915, ridge covariance | log-likelihood unbounded: auglag −151.7 with \|Θ\| = 3.7e7, trust-constr −154.6, both `verified`; SLSQP raises |

  The last row exists today for exact data. Agent 08 found the same defect there (`08-feasibility.md`, summary item 7).
- *Laplace.* Right-censored and mixed interval Laplace interactions get the kink certificate on all three solvers, and the
  oracle agrees at the solution (−230.631666). R cannot check them: `.Laplace$p(lower.tail = FALSE, log.p = TRUE)` returns
  `NULL`, from a wrong condition at `mlt_1.8-4/R/distr.R:133`, unchanged in 1.9-0.
- *Support walls.* The one exponential interval design tried is `verified` on all three solvers. That is no evidence that
  ADR 0016's fallback is unnecessary.
- *R's interval score* floors the probability at `eps^(1/3)` (`loglik.R:110-114`), so in far intervals it is not the gradient of R's likelihood. Compare values there, not scores.

**(e) Validation.** Four independent routes, all run here:

1. R at the same θ, for value, score and unscaled Hessian.
2. Separability: a one-hot fit without β and γ equals the sum of per-stratum shift fits, which the *public* API supports
   today. The joint fit agrees within 6e-14 nats on auglag for all untruncated cases (`02-separability.py`).
3. The complex-step oracle. `tests/_likelihood_oracle.py:543` needs censored rows added to `InteractionDesign`.
4. `InterceptBasis` as x-basis must reproduce the shift path. It does so bit for bit, right- and interval-
   censored, with and without β (`02-intercept-large.py`).

Route 2 is also today's workaround for `y | s ~ 1`.

### 2.4 An additional shift block: `y | s ~ x`

**(a) R.** `ctm(interacting =, shifting =)`; layout `[Θ | β | γ]` with Θ column-major. Probe values: exact −338.68036,
right/MEV −234.02839, interval −245.06029, with scaling as well −233.88908. With the default `scale_shift = FALSE` the model
is `h = (a⊗b)ᵀθ·f + x·β`, which is mltpy's shift-path convention, so ADR 0003's worry about two variants does not arise.
In `tram`, a stratum variable that also appears in the shift has its coefficient fixed at 0 (`tram_1.4-7/R/tram.R:290-308`).

**(b) mltpy.** Not possible today. `X` is the interacting covariate, so two columns give
`ValueError: x must be 1-D, got shape (120, 2)`; `offset=` can carry only a known `x·β`. Places that assume "no β":

- `_transformation.InteractionTransformation` (about 735–1030): length `p·q + q_s`, `row_terms` returns the offset only.
- `constraints.build_constraint_matrices_interaction` (690 ff.): pads γ columns, not β columns.
- `_kink.laplace_kink_rows`: sets an empty shift block for interactions.
- `tram._TramBeta.beta_` (168–170) is undefined under `interacting=`; `Lehmann` and `Polr` have no `interacting=`.
- `predict`, `simulate`, `confint` names, `summary`, and every accessor that reads `theta_[p*q:]` as γ.

The likelihood needs nothing: β is the kernels' existing `X` block. Monotonicity is unaffected, because `x·β` has no `y`-derivative.

**(c) ADRs.** 0001 Decision 2 and 0003 Decision 1 ("no additive β shift block") change to `[vec_C(Θ) | β | γ]`. 0005's
#158 amendment gains β in its support rows.

**(d) Danger: exact collinearity.** Bernstein, log-Bernstein and ordinal y-bases sum to 1, so any shift column in the span of `b(x)` is
already in the span of `a(y)⊗b(x)`. Stratum dummies next to a one-hot basis, or `x` next to a Bernstein basis in the same `x`,
make the Hessian singular. The fit should refuse or pin such columns, as `tram` does; it should not leave this to the ridge.

**(e) Validation.** R at R's θ (done), the six fits in 2.2, and a profile interval for β (2.6). A larger design (n = 5000,
6 strata, 4 shift columns, right-censored) is `verified` with the same log-likelihood on all three solvers, in 1.7 s on auglag and 0.2 s on the others.

### 2.5 Truncation

**(a) R.** Supported in every combination, scaling included: exact/normal −274.86139, right/MEV −221.48976,
interval/logistic −237.08912, with shift −220.82973, with scaling −216.01750.

**(b) mltpy.** Refused at `likelihood.py:1968-1972`. Truncation with `scaling=` is refused at 1973–1977 on the *shift path as
well*, because `_TruncRows` (2134) carries no γ block. The prototype avoids `_TruncRows`: it subtracts the interval kernel of the
window `(t_l, t_u]`. That reproduces R with scaling (2.5e-15), so one change would lift both restrictions.
Also shift-only: `_uses_data_driven_start` (1182), `_data_driven_start` (1217).

**(c) ADRs.** 0007 Decision 1 and 0013 Decision 1 both state that truncation with an interaction is rejected. 0002 for truncation with scaling.

**(d) Dangers.**

- *Several maxima.* The joint fit must find the best maximum in every stratum at once. Designs with exact, left-truncated
  data in 3 strata, about 60 rows each, 25 seeds for each of three links (`02-truncated-search.py`). Counted: joint fits more than 1e-3 nats below the best known value.

| Start of the joint fit | auglag K = 1 | auglag K = 5 | trust-constr K = 1 | trust-constr K = 5 |
|---|---|---|---|---|
| linear (today's) | 62 of 75, 1 raised | 57 | 63 | 1 |
| R's `.mlt_start`, one marginal ECDF | 10 | 3 | 6 | 2 |
| ECDF per stratum | 12 | 8 | 7 | 4 |

  The sum of the public per-stratum fits (auglag, K = 5) falls short in 8 of 75. So ADR 0013's start is a condition for lifting this
  restriction, and R's version of it is enough. Most short fits are still `verified`, since each is a local maximum.

- *No finite MLE.* If every row is left-truncated, `h = K + e^(−K)·g(y)` with `K → ∞` tends, under the min-extreme-value base, to the
  exponential-base likelihood of `g`. The same holds for logistic (`K + g`) and normal (`K + g/K`); that part is derived, only the first was checked
  numerically. In the probe design
  `rightLT_mev` this limit beats every finite point found, in all three strata: the supremum is at least −220.0707, while R reports −221.4898
  with `convergence = 0` (`02-left-truncation-limit.py`). mltpy's shift path does the same today: it stops at a lower local
  maximum and says `verified`. The joint prototype drifted along the ridge and was `rejected` on auglag and SLSQP;
  trust-constr stopped at a local maximum. In the 75 strata of the exact designs above, under three links, the ridge won only once
  in 225 stratum-link pairs (`02-truncated-ridge.py`). My guess is that censoring makes it more likely; I did not test that.

**(e) Validation.** Separability against per-stratum shift fits, which already have ADR 0007 and 0013. R at the same θ. R's fitted
optimum is *not* a safe reference here.

### 2.6 `fixed_params`, `lower`, `upper`, `theta_start` and profile intervals

**(a) R.** `mlt(fixed = c("Bs1(y):sa" = -4))` works by coefficient name on any baseline, shift or scale coefficient and removes it from
the df and from `vcov`. The comment that scale terms cannot be fixed (`mlt.R:44-76`) did not hold in the probe: `scl_z = 0` was
accepted. R has no `lower`/`upper` counterpart. `mlt()` itself has no profile method; `tram::profile.tram` (`methods.R:267`) refits
with `fixed` and covers the coefficients in `coef()`, so not the baseline; it works on stratified models.

| Right-censored MEV, 3 strata, shift | R | Prototype |
|---|---|---|
| free | −234.0283653 | −234.0283625 |
| `Θ[0, a] = −4` | −234.7338553 | −234.7338509 |
| `Θ[2, b] = 0.2` | −234.5282033 | −234.5282031 |
| `β = 0` | −234.9005561 | −234.9005560 |
| profile 95 % interval of β | [−0.5647331, 0.1104363] | [−0.5647326, 0.1104359] |

(`02-r-fixed-profile.R fixed`, `02-pins-xbasis.py`; the gate, given the pins as equality rows, says `verified` each time.)

**(b) mltpy.** Refusals in `optimizer._reject_interaction_options`: `fixed_params` 2925, `lower`/`upper` 2939, `theta_start` 2944.
`confint(type="profile")` fails through the first. What assumes one chain `θ_0 ≤ … ≤ θ_{p−1}`:

- `_rows.py`: `_validate_parameter_pins`, `_user_pins`, `_squeezed_coefficients` and `mono_rows` need a chain per column of Θ (stride q).
  `_range_rows`, `_feasible_ranges` and `_forced_coefficients` are shift-only. `FitRows.interaction` pins nothing and its `scipy()` branch ignores pins.
- `optimizer.py`: `_interaction_perturb` moves pinned coordinates; `_interaction_scipy` has no free-vector split and no warm start; no all-fixed branch.
- `model.py`: `_fixed_idx_` is always empty, `_profile_rows` returns `None` (3140), `_profile_bounds` returns `(None, None)` (3200).

`_profile.py` and `_covariance.py` work on plain functions and matrices and need no change. Agent 08 reports a profile prototype on auglag (`probes/08-06-*`).

**(c) ADRs.** 0010 Decisions 1, 6, 9, 10 and 11, per column. 0019 only in scope. 0012 Decision 10 for warm starts.

**(d) Dangers.** With a Bernstein x-basis under the exponential base, support rows couple the columns, so feasible ranges need the LPs. Squeezed
coefficients must be found per column, or the gate returns `inconclusive` (ADR 0010, Decision 9).

**(e) Validation.** R `fixed=` and `profile.tram`; separability (a pin in stratum k equals a pin in that stratum's own fit).

### 2.7 Exponential base with scaling

**(a) R.** No support rule. All four probes, scaled or not, exact or right-censored, end at `logLik = -Inf`; the unscaled ones report
`convergence = 0`. `Aareg(S | s ~ 1)` gives −235.593089, since it constrains the baseline; the unscaled prototype gives −235.593077.

**(b) mltpy.** Refused in `model.__init__` (941–947), `optimizer._reject_interaction_options` and `constraints._interaction_support_rows`
(`q_s > 0`). The stated reason is that the row is nonlinear in γ. Without offset and shift it is not: `f_i = exp(0.5·x_s·γ) > 0`, so

    (a(a)⊗b(x_i))ᵀ vec(Θ)·f_i ≥ 0   ⟺   (a(a)⊗b(x_i))ᵀ vec(Θ) ≥ 0,

which are today's unscaled rows. This is ADR 0005's first simplification, applied per row. With an offset or a shift the rows are
nonlinear, and `ScaledSupportConstraint` must take `Θ[0,:]·b(x_i)` in place of `θ_b[0]`.

| Right-censored, scale | log-likelihood | Gate |
|---|---|---|
| R `alabama::auglag`, explicit constraints | −231.79933754 | n/a |
| Prototype, SLSQP and trust-constr | −231.79933744 | verified |
| Prototype, auglag on θ | −1508.0 | rejected |

(`02-r-exponential-explicit.R`, `02-exponential-scaling.py`.)

**(c) ADRs.** 0003 Decision 5 and 0005 (Decision 2 scope, #158 amendment).

**(d) Danger.** The auglag failure is the known one (#161): the smooth extension is unbounded once the bound is violated. The shift path
fixes it by boxing `θ_0` in increment coordinates. Interactions need the same solve per column.

**(e) Validation.** Explicit-constraint `auglag` in R, as in ADR 0005 Decision 4, plus the oracle. R `mlt` is no reference.

### 2.8 x-bases that are not non-negative partitions of unity

**(a) R.** With `sumconstr = TRUE` (the default for formulas, `ctm.R:6`), monotonicity is required at the corners of the covariate box and at
all factor levels (`basefun_1.2-6/R/box_bases.R:63-91`). With `FALSE`, every column of Θ must be monotone, which is sufficient only if
`b(x) ≥ 0`. Exact normal data (`02-r-fixed-profile.R xbasis`):

| x-basis | R logLik | min h′ on the covariate box | In mltpy today |
|---|---|---|---|
| `~ u`, corners | −351.3249169 | 0.302 | yes: equals `BernsteinBasis(1)`, −351.3249194 in R |
| `~ u + w`, corners | −349.6321220 | 0.200 | no |
| `~ u + w`, column-wise | −350.6640173 | 0.311 | no |
| `~ u + I(u^2)`, corners | −348.1491773 | **−0.045** | not needed: `BernsteinBasis(2)` spans the same functions |
| Legendre(u, 2), column-wise | −351.9952769 | 0.341 | not needed, same reason |

So **R's corner rule accepts a non-monotone transformation for the quadratic basis**, silently and with `convergence = 0`. It is exact only for
bases that are linear in each covariate.

**(b) mltpy.** `basis.InteractionBasis.__post_init__` (about 1523) restricts the type, `build_constraint_matrices_interaction` repeats
the check, and `_coerce_x` allows one covariate. That excludes R's `b(horTh =, age =)` (`mlt.Rnw:1641`) and `~ x1 + x2`.
Two additions cover R's documented uses:

- *Additive basis* `(1, x_1, …, x_k)` with corner rows `(D ⊗ v)`. The prototype gives −349.6321192 (corners) and −350.6640116
  (column-wise), both `verified`, matching R to 6e-6. Corners double with each covariate: 13 covariates (`mlt.Rnw:1808`) give 8192 per y-difference.
- *Tensor basis* `b_1(x_1)⊗b_2(x_2)`. A product of non-negative partitions of unity is one again, so the constraint rows and proofs stay as they are.

**(c) ADRs.** 0001 Decision 3. **(d) Danger.** Arguments that use `b(x) ≥ 0` appear in the exponential support rule and in
the per-row quantile brackets; the additive basis must recheck both. **(e) Validation.** R for additive bases, and a grid check of `h′ > 0` on the box.

### 2.9 Suggested order of work

1. One row-bound design used by both paths. `_InteractionDesign`'s own formulas can then go. Exact fits change at rounding level (1e-15).
2. Shift block and layout, before residuals and bands (#119, #121), so that those are written once for `[vec_C(Θ) | β | γ]`.
3. Pins and profiles.
4. Truncation, with the start.
5. Exponential + scaling, tensor and additive x-bases.

For `mmlt` in v0.8.0, items 1 and 2 matter: its margins may be censored and stratified, and need per-row scores in `h`.

## 3. Candidates for v0.7.0

| Name | What it is | Parity or new | Value for theme / JOSS | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| Censored interactions | right, left, interval rows on `InteractionBasis` | parity | high / high: stratified survival models | M–L: kernels exist; design, problem, scores, `intercept_scores`, references for 4 kinds × links | medium: empty strata, walls | R at θ and fits, separability, oracle | **v0.7.0** |
| Shift block | `y \| s ~ x`, layout `[vec_C(Θ) \| β \| γ]` | parity | high / high: 6 of 8 tram vignette strata models | L: kernels free, but every accessor, `predict`, wrappers and an API choice | medium: collinearity | R fits, the six models in 2.2 | **v0.7.0** |
| `Polr` with strata | `interacting=` for ordinal responses | parity | medium / medium: partial proportional odds | S after the two above | low | R `Polr`, done on MASS housing | **v0.7.0** |
| Pins and profile intervals | `fixed_params`, `theta_start`, `confint(type="profile")` | parity (`fixed=`, `profile.tram`) | high / medium | M: ADR 0010 per column | medium: squeezing, coupled ranges | R, separability | **v0.7.0** |
| `lower` / `upper` on interactions | boundary values per column | new (R has none) | low / low | S after pins | low | separability | later |
| Truncated interactions | delayed entry in stratified models | parity | medium / medium | M: window kernel S; start, search and ADRs M | **high**: several maxima, no finite MLE | separability; R at θ only | **v0.7.0**, after censoring; first item to drop |
| Truncation + scaling | both paths | parity | low / low | S with the window kernel | medium, as above | R, oracle | later, or with the row above |
| Exponential + scaling, no offset or shift | linear support rows | new (R fails) | medium / low | M: auglag increment solve per column | medium | explicit-constraint auglag | later |
| Exponential + scaling with offset or shift | nonlinear rows | new | low / low | L | high | as above | later |
| Tensor x-basis | `b_1(x_1)⊗b_2(x_2)` | parity | medium / medium | S–M: multi-column `X`, rows unchanged | low | R `b(horTh=, age=)` | **v0.7.0** if the API takes several columns, else later |
| Additive x-basis | `(1, x_1, …, x_k)` with corner rows | parity | medium / medium: distribution regression, `Aareg` | M: new rows, brackets, support rule | medium: 2^k rows | R `sumconstr` | later |
| Polynomial or Legendre x-basis | as in R | parity | none | S | R's rule is wrong for them | n/a | never |

## 4. Open questions for the maintainer

1. **How does the user pass the shift covariates?** `X` already means the interacting covariate. I suggest a keyword `shifting=` wherever `scaling=` is accepted, as in R's `ctm`; the alternative is a fit-time argument.
2. **May the exact interaction path move to the shared kernels**, accepting changes at rounding level?
3. **Collinear shift columns:** refuse with `ValueError`, or pin at 0 as `tram` does?
4. **Strata without information:** should the fit warn or raise when a column of Θ has no row, or no exact or bounding row? The gate cannot see this.
5. **Truncation:** is it acceptable to ship it knowing that `verified` can mean a local maximum below a supremum at infinity? The shift path already has this property.
6. Should the two R defects (`.Laplace$p`; corner rule for non-linear bases) be reported upstream?

## 5. Unverified

- The frequency of walled exponential interaction fits that end unverified; one design only.
- Where censoring pushes a left-truncated likelihood to its ridge at infinity; one design only.
- Large designs: one was run (n = 5000, section 2.4), not a corpus.
- Whether R's `scl_` coefficients can always be fixed; one case only.
