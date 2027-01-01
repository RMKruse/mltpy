# 04 — The R transformation-model ecosystem and mltpy after v0.7.0

## 1. Summary

1. **Censored and ordinal rows on `InteractionBasis` decide most of the list**: 13 of the 14 interacting models in R's `mlt` vignette need them, and mltpy fits none of the 14 as written.
2. **Interaction plus shift is the second gap, and no ticket covers it**: R's `y | s ~ x` (stratified Cox) has no mltpy layout.
3. **`Aareg` works today for exact data and one covariate.** Censored rows, two or more covariates, and R's degrees of freedom or left truncation each need one named addition. Its basis is linear in time, not log time.
4. **`cotram` is a thin layer**: 8 of 8 fits match R with today's code, and 8 of 8 with R's default support once a 25-line scratch basis extrapolates `h`.
5. **`mmlt` unlocks `Compris` and `mcotram`; `mtram` needs its own likelihood.** Two-event `Compris` could be deterministic in mltpy; it is Monte Carlo in R.
6. **Order:** v0.7.0 = blocks A–D (section 2.7), then `Aareg`; next `cotram`; v0.8.0 `mmlt` with `Compris` and `mcotram`; then `mtram`, penalties, mixed effects.
7. **Do not port trees, forests or boosting.** Refits already take 2–14 ms; document the hooks instead.

## 2. Findings

Versions run: mlt 1.8-4, tram 1.4-7, basefun 1.2-6, cotram 0.6-1, trtf 0.4-3 (R 4.6.1);
mltpy at `9d19150`. The `R/` code of tram 1.4-7 and 1.4-8 is identical (`diff -rq`).

### 2.1 `Aareg`: an interacting model with one pin

**What R does** (tram 1.4-7, `R/models.R:49-108`):

- `Aareg(y | x ~ 1)` is `ctm(response = a(y), interacting = x)` with
  `todistr = "Exponential"`. So `h(t|x) = a(t)ᵀ(θ₀ + xθ₁)` is the cumulative hazard itself,
  additive in `x`. Constant shift terms are an error (`:64`).
- The basis is a Bernstein polynomial in **linear time** on `[0, b]`: the support start is
  overwritten with 0 (`:75-80`). The probe prints `log_first: FALSE`. The premise that it
  is a log-time model is wrong.
- Every `Bs1` coefficient is fixed at 0, so that `h(0|x) = 0` (`:85-100`).
- Monotonicity is required at the corners of the covariate box, not per column.
  `basefun::b(sumconstr = TRUE)` builds `V ⊗ D`, with one row of `V` per combination of
  covariate minima, maxima and levels (`R/box_bases.R:63-85`; the default for formulas,
  mlt `R/ctm.R:6`). Two covariates give 24 rows for 21 parameters.

**What mltpy reaches** (probe 04-aareg, GBSG2 data):

| Model | mltpy route | mltpy logLik | R logLik |
|---|---|---|---|
| exact, `y \| horTh` | `InteractionBasis(Bernstein, OneHot(2))`, exponential | −2230.835079 | −2230.835132 |
| exact, `y \| age` | same with `BernsteinBasis(1, range(age))` as x-basis | −2228.648305 | −2228.648307 |
| right-censored, `y \| horTh` | two shift fits with `lower=0`, summed | −2611.96297744 | −2611.96297760 |
| right-censored, `y \| horTh` | scratch optimiser with `V ⊗ D` rows | −2611.96297749 | −2611.96297760 |
| right-censored, `y \| age` | scratch optimiser | −2613.779472 | −2613.779473 |
| right-censored, `y \| horTh + age` | scratch optimiser, 24 rows | −2609.874187 | −2609.874188 |

mltpy is at or above R in every row. All mltpy fits (rows 1–3) are verified. The scratch
rows show that the block is sufficient; they are not library code.

- **Why no pin is needed for exact data.** The log-likelihood is `Σ log h′ − h`, so
  lowering `h(0|x)` always helps, and the support rule `h(0|x) ≥ 0` (ADR 0005) then binds at
  0. The probe returns `Θ[0, ·]` of order 1e-28. The same holds with right- and
  interval-censored rows: unpinned one-level shift fits give θ₀ of order 1e-24
  (probe 04-survtram).
- **Where the pin is still needed:** degrees of freedom (`n_free_params_` 14, R 12, so AIC
  differs), left-censored rows (a larger `h(0)` helps them), and left truncation (the
  constant cancels, so `h(0)` is not identified; probe 04-survtram adds 1 to every
  coefficient and the log-likelihood does not move). `fixed_params=` raises
  `NotImplementedError` on `InteractionBasis`.
- **One numeric covariate needs no new x-basis.** Order-1 Bernstein in `x` spans `{1, x}`
  and its two columns are R's two corners.
- **Two or more covariates do.** The additive basis `(1, x₁, x₂)` is not a partition of
  unity, so ADR 0001, Decision 3 rejects it. The general row block is `V ⊗ D`; today's
  `D ⊗ I_q` is the case `V = I`.

**Missing blocks:** censored interaction (A), corner rows for additive x-bases (C), pins on
`vec(Θ)` (D); support narrower than the data (E) for the help-page call `support = c(1, 1500)`.
**Maturity in R:** two NEWS entries, no vignette, demo or test in tram 1.4-7 calls it.
tramME moved its Aalen model to a development branch in 1.0.0 (`NEWS.md:71-75`).

### 2.2 `cotram`: thin today

`cotram(y ~ x)` is `tram()` on the interval `(y−1, y]`, with 0 left-censored, on
`log(y + 1)` by default (cotram 0.6-1, `R/methods.R:32-39`, `R/models.R:32-43`). That is an
interval-censored shift fit.

Probe 04-cotram (birds data, n = 258, six covariates) fits 4 links × log/linear ×
`prob = 1`/`0.9`:

- 16 of 16 fits are verified: the 8 with `prob = 1` use today's code, the 8 with `prob = 0.9`
  a scratch basis (see the gap below). mltpy's log-likelihood exceeds R's by 1e-9 to 3e-5 and
  is never lower. `β` differs by at most 7.6e-6.
- `P(Y = q)` by differencing the CDF matches `predict(type = "density")` within 1.3e-5.
- `vcov()` and score residuals work unchanged.
- **The one gap:** R's default support ends at the 90 % quantile and extrapolates `h`
  linearly above it (basefun `R/Bernstein.R:222` ff.). mltpy raises `ValueError`; the scratch
  basis adds that extrapolation in 25 lines.
- `cotram(y | s ~ x)` needs blocks A and B. `mcotram` is `mmlt` on count margins with Halton
  points fixed for the whole fit (`R/mcotram.R:12-24`), so it belongs to v0.8.0.

**Missing blocks:** a wrapper (count coding, discrete density and hazard, `+1` handling) and
support narrower than the data (E).

### 2.3 `Compris` and `mtram`

**`Compris`** (tram `R/Compris.R:67-129`) builds one `Surv` per event, fits a smooth model
for the first event and a parametric `Survreg` for the others, and calls `Mmlt`. Its help
page calls it "a highly experimental approach". No interacting model is required.
Probe 04-compris (simulated, n = 200, two events, 12 parameters, 2.0 s per R fit):

- An event row has one exact and one right-censored margin, so it is closed form. Only
  administratively censored rows (40 of 200) need a two-dimensional integral.
- With R's Monte Carlo (M = 1000) the log-likelihood is −194.494 with seed 1 and −194.502
  with seed 2. The exact value at the seed-1 estimate is −194.508. The dependence
  parameter moves from −0.183 to −0.147 between seeds.
- scipy's normal CDF gives identical values in two dimensions but varies by 3e-6 between
  calls in three and four (scipy 1.18.1, probe 04-mvn-cdf). So mltpy could offer a
  reproducible two-event model that R lacks; more events need kernel F.

**Missing blocks:** `mmlt` with right-censored margins; the normal-rectangle kernel (F) only
for three or more events.

**`mtram`** (tram `R/mtram.R`) gives a fitted `mlt` model a Gaussian cluster covariance
`I + ZΛΛᵀZᵀ` with marginally interpretable coefficients. Paper: Barbanti & Hothorn,
doi:10.1093/biostatistics/kxac048 (arXiv:1910.09219).

- Exact data: a closed-form multivariate normal likelihood; R codes its gradient by hand (`:123`, `:153`).
  About 20 lines of numpy reproduce R's value to 6e-14 for probit and logit
  (probe 04-mtram; Orthodont data, −216.531061107 and −217.590316855).
- Censored data: one-factor sparse-grid quadrature through `lpRR` (`:17`, `:210`), which is
  deterministic for a given grid. Mixed exact and censored data are an error (`:62`).
- It takes interacting margins: `mtram(BoxCox(distance | Sex ~ age), ~ (1 | Subject))`
  converges with log-likelihood −200.918 (probe 04-survtram.R).

**Missing blocks:** a joint cluster likelihood and a quadrature grid. It shares the map
`z = Φ⁻¹(F(h))` with `mmlt`, not the kernel F.

### 2.4 `survtram`: what "survival analysis with tram" needs

`survtram` is a vignette, not a function. The paper is Siegfried, Tamási & Hothorn,
"Smooth transformation models for survival analysis: A tutorial using R", *Stat. Methods
Med. Res.* 35(5), 2026, doi:10.1177/09622802251414595 (arXiv:2402.06428). It is the natural
yardstick for a JOSS claim of being an alternative in survival analysis. Its data mix exact,
interval- and right-censored rows.

| Tutorial model (survtram.Rnw line) | R call | mltpy today | Missing |
|---|---|---|---|
| Weibull PH (1484) | `Survreg(iDFS ~ arm)` | yes | — |
| Flexible Cox (1523) | `Coxph(iDFS ~ arm)` | yes | — |
| Stratified Cox (1596) | `Coxph(iDFS \| strat ~ arm)` | no | A, B |
| Non-proportional, scale term (1649) | `Coxph(iDFS ~ arm \| arm)` | yes | — |
| Time-varying effect (1713) | `Coxph(iDFS \| arm ~ 1)` | no | A |
| Time-varying plus age (2441) | `Coxph(iDFS \| arm ~ age)` | no | A, B |
| Dependent censoring (1871) | `Coxph(Surv(t, 3-level event) ~ arm)` = `Compris` | no | `mmlt` |
| Mixed-effects Cox (1996) | `CoxphME(... + (1 \| Block))` | no | H |
| Marginal clustered Cox (2116) | `mtram(Coxph(...), ~ (1 \| Block))` | no | `mtram` |
| Age-varying effect (2225) | `CoxphME(... + s(age, by = arm))` | no | G (unpenalised: a shift design) |
| Survival tree (2289) | `trafotree(Coxph(...))` | no | tree algorithm |
| Gamma frailty (2365) | `Coxph(..., frailty = "Gamma")` | no | I |
| Proportional odds (2414) | `Colr(iDFS ~ arm)` | yes | — |

Probe 04-survtram runs seven of these model types on simulated data with 79 exact, 88
interval- and 133 right-censored rows (n = 300):

- The four "yes" rows are verified in mltpy. The log-likelihood difference to R is
  +3.9e-08 (Weibull), −8.3e-09 (Cox), −2.2e-08 (scale term) and +3.4e-05 (`Colr`, where
  mltpy is higher and β differs by 1.1e-3).
- The stratified, time-varying and time-varying-plus-age models fit in R and raise
  `InteractionBasis supports exact data only; got 221 censored row(s)` in mltpy.
- **Small API gap:** the four fits needed `ConditionalTransformationModel`. `Coxph`,
  `Lehmann` and `Survreg` hard-code right censoring and `Colr` and `Lm` hard-code none
  (`tram.py:754, 812, 923, 1075, 1347`); only `BoxCox` has a `censoring=` argument.

### 2.5 How much of the ecosystem is interacting

**In `mlt`'s own vignette** (mlt.docreg 1.1-15, `vignettes/mlt.Rnw`), all 14 models with
`interacting=`:

| Models (line) | Response | Needs |
|---|---|---|
| CHFLS_3 (1335), CHFLS_5 (1466), treepipit (1891) | ordinal | A |
| CHFLS_4 (1345) | ordinal | A, B |
| CHFLS_6, _7 (1478, 1485), iris (1514) | ordinal | A, C |
| GBSG2_4, _7 (1375, 1578) | right-censored | A |
| GBSG2_5 (1417) | right-censored | A, B |
| GBSG2_8 (1640) | right-censored | A, C (tensor x-basis) |
| BostonHousing BHi, BHi2 (1808, 1820) | right-censored (`cmedv < 50`, 1137) | A, C, E |
| head circumference (1698) | exact | E |

Only the last model avoids block A. It has data outside its 10–90 % support, so it needs E,
or a support that covers the data (not run).

**In the packages:**

- *Needs interacting:* `Aareg`; stratified and time-varying models of every tram wrapper.
- *Accepts interacting:* `mmlt` margins (the undernutrition demo uses
  `BoxCox(stunting2 | cage ~ 1)`, `demo/undernutrition.R:41-45`), `mtram`, tramME (`β₀` is
  "baseline & interacting", `src/tramTMB.cpp:152`), tramnet (strata in the unpenalised
  part), trtf (nine interacting base models in `demo/BMI.R`), `stmboost`, cotram.
- *Interaction by other means:* `ctmboost` and transformation forests let the whole
  parameter vector depend on `x`. `ctmboost` therefore refuses a base model with
  `interacting` or `shifting` (`R/tbm.R:152-153`).
- *No interacting:* tramvs selects shift and scale terms; its `R/`, tests and help pages never
  mention `interacting` (grep). It also has a version for `mmlt` (`R/mmltvs.R`).

### 2.6 Overview of the packages

CRAN dates were read on 2026-12-31. "Lines" is `wc -l` over `R/`, comments included, plus
`src/`. Paper titles, authors and years were checked against Crossref and the paper's or
arXiv's abstract page; only abstracts were read unless noted.

| Package | Purpose | How it uses mlt | Lines; dependencies | Version, date; first release | Main paper |
|---|---|---|---|---|---|
| **tramME** | mixed effects and penalised smooth shifts | takes designs and constraints from a `ctm`; own likelihood in TMB (C++), Laplace approximation, automatic differentiation | 5367 + 379; TMB, mgcv, nlme, alabama, coneproj | 1.0.8, 2025-09-08; 2020 | Tamási (2025), JSS 114(11), doi:10.18637/jss.v114.i11; Tamási & Hothorn (2021), doi:10.32614/RJ-2021-075 |
| **trtf** | transformation trees and forests | `update()` with weights and `estfun()` per node; one weighted refit per new observation | 787; partykit, libcoin | 0.4-3, 2025-01-29; 2018 | Hothorn & Zeileis (2021), "Predictive Distribution Modeling Using Transformation Forests", doi:10.1080/10618600.2021.1872581 |
| **tbm** | boosting of shift and full transformation models | refits with an offset (`stmboost`); score and likelihood at one parameter vector per row (`ctmboost`) | 338; mboost, coneproj | 0.3-11, 2026-06-10; 2019 | Hothorn (2020), doi:10.1007/s11222-019-09870-4 |
| **cotram** | count regression | thin layer over `tram()` and `mmlt()` | 417; tram, qrng | 0.6-1, 2026-06-09; 2019 | Siegfried & Hothorn (2020), doi:10.1111/2041-210X.13383; joint counts: arXiv:2201.13095 |
| **tramnet** | elastic net on shift terms | extracts the designs, writes its own convex problem | 2125; CVXR, mlr3mbo | 0.1-0, 2026-10-16; 2020 | Kook & Hothorn (2021), doi:10.32614/RJ-2021-054 |
| **tramvs** | best-subset selection (abess), also for `mmlt` | repeated `tram()` fits with `fixed=`, score residuals | 881; tram, cotram, future | 0.0-10, 2026-10-17; 2022 | Siegfried, Kook & Hothorn (2023), doi:10.1080/00031305.2023.2203177; Zhu et al. (2020), doi:10.1073/pnas.2014241117 |
| **mlt.docreg** | vignette and regression tests for mlt | no functionality | 15; many for tests | 1.1-15, 2026-10-23; 2016 | Hothorn (2020), JSS 92(1), doi:10.18637/jss.v092.i01 |

Notes on maturity and use:

- **tramnet** 0.1-0 is young for all its releases: its NEWS says the ridge part was scaled by
  `λ²` instead of `λ` and that several methods used the wrong sign for `Lm`, `BoxCox`,
  `Lehmann` and `Survreg`. The code marks interval censoring "does not work" and truncation
  "TODO" (`R/tramnet.R:204-289`). Validate against 0.1-0 or later only, or against glmnet.
- **trtf** is stable but quiet: its 2025 release only updates suggested packages.
- **mlt.docreg** is a source of reference cases: its tests compare mlt with survreg, flexsurv,
  truncreg, rms and Kaplan–Meier.
- CRAN lists two more reverse dependencies that the task did not name: **tramicp** 0.1-1
  (2026-10-17; causal feature selection from score residuals, Kook et al.,
  doi:10.1080/01621459.2024.2395588) and **counterfactuals** 1.0.0 (suggests mlt).
- **Refits are cheap in mltpy.** Probe 04-refits repeats 20 forest-weighted refits of trtf
  (n = 299, order 6): all verified, weighted log-likelihood never below R's; 14 ms per refit
  with auglag, 2 ms with SLSQP, 9 ms in R. The missing part of a forest is the tree
  algorithm, not the refit.

### 2.7 Shared building blocks

| | Block | Needed by |
|---|---|---|
| **A** | censored, ordinal and truncated rows on `InteractionBasis` | `Aareg`, stratified and time-varying survival, 13 of 14 vignette models, strata in cotram / tramME / tramnet / trtf, censored interacting margins in `mmlt` |
| **B** | shift block next to an interaction, `[vec Θ \| β \| γ]` | `y \| s ~ x` everywhere |
| **C** | monotonicity rows `V ⊗ D` for additive and tensor x-bases | `Aareg` with ≥ 2 covariates, non-proportional odds, distribution regression |
| **D** | pins on `vec(Θ)` entries | `Aareg` (df, truncation), profile intervals and score tests on interactions, the two-stage, ACS and sequential `mmlt` fits |
| **E** | support narrower than the data, linear extrapolation | cotram default, `Aareg` help page, growth curves |
| **F** | normal rectangle probabilities with given quasi-random points, later their gradient | `mmlt` with ≥ 2 censored margins, `Compris` with ≥ 3 events, simultaneous bands |
| **G** | penalty term in the objective (quadratic, L1) | tramnet, tramME smooths |
| **H** | random effects: Laplace approximation, sparse designs | tramME |
| **I** | base distribution with an estimated parameter (frailty, cure rate) | `Coxph(frailty=)`, `mlt::fmlt`, `mlt::cmlt` (`R/mlt.R:866-905`) |
| **J** | warm-started refits with changed weights or offset; likelihood at one θ per row | trtf, tbm, tramvs |

Block B has no open ticket (title search on GitHub, 2027-01-01). Checked (probe 04-strata-shift, exact GBSG2 rows): `y | s ~ 1` matches R
(−2226.904428 against −2226.904433). `y | s ~ age + pnodes` raises
`ValueError: x must be 1-D` in mltpy. A scratch fit of that model reaches −2215.574347;
R gives −2215.574411 with cell-means coding and −2215.574973 with treatment contrasts.

### 2.8 What v0.7.0 can do for v0.8.0 (`mmlt`)

From `research/mmlt-internals/README.md` and the open tickets #151–#154 of map #128.

**Helps:**

1. **One evaluator for exact and censored interaction rows.** R accepts any `mlt` margin,
   row by row exact or interval-type. If block A extends the existing censoring kernels
   instead of copying them, shift, interaction and mixed layouts give `mmlt` the same four
   quantities: `h`, `h′` and their θ-gradients, plus values at both interval ends.
2. **Keep the gradients on `FittedTransformation`.** `evaluate(jacobian=True)` already
   returns `∂h/∂θ` and `∂h′/∂θ` on both layouts (`_transformation.py:191-225`). `confband()`
   (#121) should read them there. `mmlt`'s score is a chain rule through exactly these.
3. **Pins on `vec(Θ)` (D).** `mmlt` starts from a fit with all marginal parameters fixed.
4. **A constraint interface that takes rows, not a basis type (C).** `mmlt` stacks the
   margins' rows block-diagonally and leaves λ free.
5. **Build the simultaneous-band integral as kernel F**: an explicit point matrix in, a log
   probability out, as `mvtnorm::lpmvnorm` does. R's `mmlt` is reproducible only with the same
   point matrix. A band based on simulated maxima would be simpler but leaves nothing for
   v0.8.0.
6. **Keep `_covariance.covariance()` free of basis types**; #154 can then reuse the
   active-set form where R's `vcov.mmlt` is unreliable.

**Hinders:**

1. A second, exact-only copy of residual or band formulas inside `model.py`.
2. A new layout that places β behind γ or hides it in `Θ`. `mmlt`'s vector is
   `[ϑ₁ | … | ϑ_J | λ]`, so each margin needs one fixed, named layout.
3. More `isinstance(basis, InteractionBasis)` branches with a different meaning in each
   method. A third layout (B) multiplies them.

### 2.9 Sensible order after v0.7.0

1. **`cotram`-style count model.** Small, validated above, and useful to a wider audience.
2. **v0.8.0 `mmlt`**, two margins first, with a deterministic bivariate normal. Then
   `Compris` for two events and `mcotram` as wrappers.
3. **`mtram` for exact data**, then frailty (I). Both are small and closed form.
4. **Penalties (G)**: ridge and lasso on shift terms, validated against glmnet and tramnet
   0.1-0. Ridge is also the first step to smooth terms.
5. **Mixed effects (H).** The largest item: the gradient of a Laplace
   approximation needs third derivatives (derived), which tramME gets from TMB, and
   mltpy's rules exclude finite-difference gradients and ask for discussion before any new
   dependency.
6. **Trees, forests, boosting, subset selection:** no port. Document the hooks (weights,
   offset, `estfun()`, `fixed_params`) with one worked example.

## 3. Candidates for v0.7.0

| Name | What it is | R parity or new | Value: theme / JOSS | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| A. Censored interaction rows | right, left, interval, ordinal data on `InteractionBasis` | parity | high / high: opens stratified and time-varying survival | L: likelihood, Hessian, gate, residuals | medium: new solver cases | R `ctm(interacting=)`; per-stratum shift fits | v0.7.0 (details: r-censoring report) |
| B. Interaction plus shift | `y \| s ~ x`, layout `[vec Θ \| β \| γ]` | parity | high / high: stratified Cox | M–L: third layout through every accessor | medium: layout decision, ADR | R `tram(y \| s ~ x)`; scratch fit above | v0.7.0 |
| C. Corner rows `V ⊗ D` | additive and tensor x-bases | parity (`sumconstr`) | high / medium | M: rows exist; validation of x-bases, extrapolation in `x` | medium: 2^q rows; box, not data hull | R `sumconstr = TRUE`; probe D | v0.7.0 if A lands |
| D. Pins on `vec(Θ)` | `fixed_params` on interactions | parity (`fixed=`) | high / medium: profile intervals | M: ADR 0010 rules on two-dimensional Θ | medium | R `mlt(fixed=)`, `Aareg` df | v0.7.0 |
| `Aareg` wrapper | additive hazards | parity | high / medium: one more survival model, a good notebook | S after A, C, D | low; R's version is little used | probe 04-aareg | v0.7.0, last |
| `censoring=` on the tram wrappers | interval-censored `Coxph`, `Survreg`, `Colr`, `Lehmann` | parity | low / medium: the survtram tutorial's data | S: the engine already does it | low | probe 04-survtram, 4 fits | v0.7.0 |
| E. Support narrower than data | linear extrapolation of `h` | parity | low / medium | M: caches, bounds checks, quantiles | medium: touches every path | probe 04-cotram, 8 fits | later, with `cotram` |
| `cotram` wrapper | count regression | parity | none / high | S: coding, discrete density | low | probe 04-cotram, 16 fits | later: first item after v0.7.0 |
| F. Normal rectangle kernel | for simultaneous bands | parity | medium / medium | M | medium: Monte Carlo parity | `mvtnorm` with exported points | v0.7.0 only if simultaneous bands are in |
| `mtram`, exact data | clustered data | parity | none / medium | M | low | probe 04-mtram | later |
| I. Frailty, cure rate | base with a parameter | parity | none / low | S–M | low | R `fmlt`, `cmlt` | later |
| `Compris` | dependent censoring | parity; two-event version deterministic | none / medium | S after `mmlt` | medium: weak identification | R with several seeds | v0.8.0 |
| G. Penalties | tramnet | parity | none / medium | M–L: gate and covariance under a penalty | medium | glmnet, tramnet ≥ 0.1-0 | later |
| H. Mixed effects | tramME | parity | none / high | L: Laplace gradients by hand | high | tramME, lme4 | later |
| trtf, tbm | trees, forests, boosting | parity | low / low | L: tree and boosting engines | high | — | never as a port; document hooks |
| tramvs | subset selection | parity | none / low | S | low | tramvs, abess | never in core; example at most |

## 4. Open questions for the maintainer

1. Is stratified plus shift (`y | s ~ x`, block B) in v0.7.0? Without it censored
   interactions still do not give a stratified Cox model.
2. Should `Aareg` follow R exactly (pinned `Bs1`, df 12) or rely on the support rule
   (df 14)? Parity of AIC needs the pin.
3. May the count model ship in a v0.7.x release, although it is outside the theme?
4. Is the survtram tutorial the target for the JOSS claim? Blocks A and B plus `mmlt` would
   cover 8 of its 13 models; 4 work today.
5. Should additive x-bases enforce monotonicity on R's covariate box, or on the observed
   covariate hull, which is less strict but differs from R?

## Probes

In `probes/`: `04-aareg.{R,py}`, `04-cotram.{R,py}`, `04-compris.R`, `04-mtram.{R,py}`,
`04-refits.{R,py}`, `04-strata-shift.{R,py}`, `04-survtram.{R,py}` and `04-mvn-cdf.py`, each
with its output (`*.out`). The R script of a pair runs first and writes its data to a scratch
folder given as argument.

Not verified: the head circumference model (`gamlss.data` is not installed); the censored
`mtram` likelihood; tramME, tramnet, tramvs and tbm were read, not run; the abess paper was
checked by metadata only; the tutorial's own data (CAOsurv) were not used.
