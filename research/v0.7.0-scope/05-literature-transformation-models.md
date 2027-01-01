# 05 Literature on transformation models since 2018: inference, diagnostics, reliable estimation

> **Corrected by the independent check** ([report 11](11-verification-sources.md)). Section 1, point 1 and sections 2.2 and 3: coverage studies near this topic do exist (two of this report's own sources, and Bower et al. 2021, 10.1080/03610918.2019.1634201). What we did not find is one of *maximum-likelihood* intervals for a response-varying effect, or of a simultaneous band for h or β(y). Section 2.3: the worst Wald size is 0.111 at 15 covariates, and permutation sizes span 0.046 to 0.056, for a marginal effect, not an interaction. Chen et al. studied GLM and Cox models, no CTM. Further wording notes are in report 11.

Agent `lit-ctm`. Sources opened 2026-12-31 and 2027-01-01. Keys such as [HMB18]
refer to section 5, which also says how much of each paper I read.

## 1. Summary

1. **There is a gap that mltpy can fill.** I found no coverage study of response-varying or stratified effects, or of simultaneous bands, in CTMs, and no theory for CTM fits with active monotonicity rows.
2. Active rows are the normal case: at least one in 82 to 100 % of my stratified fits. The default Wald intervals for h then covered 0.92 to 0.995.
3. The active-set covariance has a published precedent [MCHM22]. In my probe it is narrower, not wider as our docstring says.
4. **Density and hazard intervals depend on the order.** At order 6 and n = 1000, nominal 95 % intervals for a Gamma density covered 0.56 at the 5 % quantile; at order 10, 0.98. Intervals for h stayed near 0.95. Hazards use h′ too; I did not measure them.
5. Bands: build one simultaneous band on h, make its limits monotone, invert it for quantiles. Theorems say that no step loses coverage.
6. The χ² likelihood-ratio test for "is the interaction needed?" is not safe. The literature uses permutation tests on the null model's score residuals.
7. Residuals: score residuals for tests; randomised survival probabilities for plots, per stratum. For the logistic base, R's score residual already is the probability-scale residual.
8. A bootstrap does not repair the boundary problem by itself. Leave it out of v0.7.0.

## 2. Findings

### 2.1 Asymptotics when monotonicity rows are active

**What is proved.** Hothorn, Möst and Bühlmann prove consistency and normality for a
fixed order, a compact parameter space and a correctly specified model [HMB18, Thm 1–3].
They never mention a parameter on the boundary. For a growing order they refer to
McLain and Ghosh (2013), which I could not open.

**The nearest result.** Ma et al. fit a Cox model with a non-negative baseline and
interval censoring. They "frequently experience active constraints", and without
special treatment the information matrix can fail to be positive definite. Their Theorem 2 gives

    √n (η̂ − η₀) → N(0, F̃⁻¹ G F̃⁻¹),   F̃⁻¹ = U (Uᵀ F U)⁻¹ Uᵀ,

where U removes the active constraints.

- This has the form of our active-set covariance (ADR 0014) and of `P(PᵀHP)⁻¹Pᵀ` (ADR 0010). Neither ADR cites a precedent; this is one.
- The assumption that matters: the active rows are those of the true parameter. In a CTM they are often active by chance.
- Their simulations: coverage near 95 % for β, poor in small samples for the baseline hazard at the 75th percentile.
- `cgam` conditions on the active face in the same way [LM19].

**Likelihood ratio and profile intervals.** For tests of parameters on the boundary, the LR
limit is a mixture of χ² distributions, and nuisance parameters on the boundary change its
weights [BS26]. In general the limit depends on which nuisance parameters lie there, which
is unknown [CNPR22]. I infer that the χ²₁ cut-off of profile `confint()` is not exact when
a monotonicity constraint truly binds; neither paper treats that case.

**Bootstrap.** The ordinary bootstrap is not a remedy.
- With a Gaussian limit it is consistent only if the functional is fully differentiable [FS19]. A projection onto a cone is not, at the boundary.
- Percentile intervals under an ordering constraint can cover too much or too little near the boundary [WML17].
- A repair exists: generate the bootstrap data from a parameter shrunk to the boundary [CNPR22]. It needs a tuning rate and is worked out for tests, not for bands.

**Probe** (`probes/05-active-constraint-coverage.py`). Bernstein ⊗ one-hot(2), Normal
base, strata of n and 4n rows, 1000 samples per design, pointwise nominal 95 %
intervals in the small stratum at the 5, 25, 50, 75 and 95 % quantiles. Monte Carlo se
0.007 at 0.95. All 18,000 fits were `verified`. "Default" is `inv(H)`, as in R; "active-set" is the form above.
Truths: *linear* (interior), *flat* (on the boundary), *gamma* (Gamma(3), outside the model).

| Design | Fits with an active row | h, default | h, active-set | log f, default | log f, active-set |
|---|---|---|---|---|---|
| order 6, n = 50, linear | 100 % | 0.965–0.987 | 0.949–0.959 | 0.982–0.993 | 0.947–0.965 |
| order 6, n = 50, flat | 100 % | 0.962–0.984 | 0.950–0.957 | 0.980–0.995 | 0.950–0.970 |
| order 6, n = 1000, linear | 82 % | 0.948–0.954 | 0.943–0.952 | 0.965–0.975 | 0.949–0.957 |
| order 10, n = 50, linear | 100 % | 0.971–0.986 | 0.950–0.961 | 0.993–1.000 | 0.949–0.961 |
| order 10, n = 1000, flat | 100 % | 0.955–0.961 | 0.941–0.953 | 0.978–0.987 | 0.941–0.953 |
| **order 6, n = 1000, gamma** | 100 % | 0.924–0.957 | 0.903–0.952 | **0.558–0.950** | **0.346–0.920** |
| order 10, n = 1000, gamma | 100 % | 0.952–0.960 | 0.933–0.959 | 0.976–0.987 | 0.913–0.946 |

- Inside the model the default is safe but wide. The active-set form is close to nominal, 0.914 at worst, with density intervals up to about 40 % shorter.
- Outside the model the active-set form loses its reserve first. Keep `inv(H)`, R's choice, as the default.
- **Docstring error.** `vcov(regularize="auglag")` is said to inflate standard errors and widen `confint` and `confband` (`model.py:2101-2103`). When H is positive definite the opposite holds: `V − V_active` is positive semidefinite. On one fit every standard error shrank, to 0.03 to 0.58 of the default (`05-psr-and-active-vcov.py`).

### 2.2 Published coverage of `mlt`

| Source | Target | Result |
|---|---|---|
| [THLHS20] | shift coefficient β, n = 50 to 1000 | 0.941 to 0.954 |
| [CKK24, Fig. 5] | nonlinear shift effects, n = 100, MLT with parametric bootstrap | level not held, theirs held |
| [SH23] | covariate-specific ROC summaries, score intervals | near nominal if F_Z is right; worse for `BoxCox` and `Coxph` at high AUC under the wrong F_Z; `Colr` robust |
| [GMG24] | functional time-transformation model, Wald, order by AIC | 0.92 to 0.98 averaged over the grid, 100 samples |
| [BWK26, Table 1] | conditional CDF, location-scale model with bootstrap, model misspecified | 0.671 at nominal 0.90 |

None of them covers a response-varying effect or a simultaneous band. Agents 01, 03 and
08 already measured parts of this: whole-curve coverage 0.75 to 0.84 for pointwise and
0.955 to 0.973 for simultaneous bands (01), effect measures (03), five points of h(y|x) (08).

**Designs worth reproducing**
- [CKK24, §4.1]: Y = x₂/(x₁ + 0.5) + ε/(x₁ + 0.5), n = 200, with 0 to 5 noise covariates. The full model is `a(y) ⊗ b(x₁)` and so on: a true interaction.
- [SKH23]: h = logit(F_χ²₃(y)), β and γ in {0, 0.5, 1}, n = 500. For scaled fits.
- The probe above, for active rows and unequal strata.

### 2.3 Is the interaction needed? Tests without a refit

**What to avoid.**
- Chen et al. compare global tests for treatment-effect heterogeneity. Standard global interaction tests "using the asymptotic chi-squared distribution cannot be recommended" [CSSZHB26, §5]; an LR test needs a bootstrap, and tests on score residuals work well. They advise centring the treatment indicator.
- In CTMs the active rows add their own error. Agent 03 measured it: at the default order the χ² LR test of a constant against a response-varying effect rejects 1.3 % at nominal 5 %, and the Rao test 20.6 %.
- Wald tests are liberal in small samples with many covariates [DH26]. The worst case is 0.104 at nominal 0.05: survival data, 15 covariates, misspecified model [WBD26].

**What works.**
- *Permutation test on score residuals.* T = Σ wᵢ sᵢ, with s from the null model with an artificial intercept. Size 0.048 to 0.056 in all their scenarios, one fit only [WBD26]. It assumes known randomisation; within strata, permute within strata. This is `tram::perm_test`.
- *Location-scale score test.* Bivariate test of β = γ = 0 from the unconditional fit [SKH23].
- *Residual × residual test (GCM).* Correlates the score residual with E − Ê(E|X) and keeps its level under slight misspecification, where the Wald test does not [KSLHP25]. It needs a regression of E on X. This is `tram::robust_score_test`.
- *Full score vector against x* finds a missing interaction, not only a missing shift [HZ21]. `score_matrix` already provides the scores.

**A simpler look at the same question.** A simultaneous band for the deviation
function β(y). Hothorn et al. do this for GBSG-2: a constant log hazard ratio fits
inside the 95 % band of the time-varying effect, so there is no reason to doubt
proportional hazards [HMB18, §5]. The 2026 tutorial does it for stratified,
interval-censored survival data [STH26, Fig. 6]. Both are ready examples for a
notebook; the second needs censored interactions.

**A cheaper model.** A location-scale model can replace a stratified one: 18 instead of 32
parameters in the blood-loss example [SKH23]. mltpy has both; the docs should compare them.

### 2.4 Bands

1. **Critical value.** Max-|t| from the joint normal law of the estimates [HBW08], as in R's `confband`. It is asymptotically narrower than Bonferroni, also in nonlinear models, and can be simulated from N(0, V̂) [MP19]. It assumes a normal θ̂, so section 2.1 applies.
2. **Monotone limits.** The limits of a band for a CDF need not be monotone. Rearranging them never lowers coverage and never lengthens the band [CFG09, Prop. 3].
3. **Quantiles.** Inverting a simultaneous CDF band gives a quantile band with no loss of coverage. Differences of such bands cover quantile effects between strata, possibly conservatively. One maximum over y and strata makes them joint [CFMW20, Thm 1–2, Alg. 1].
4. **Grid.** The number of grid points must grow faster than n^(1/4) [T26]: about 6 at n = 1000 and 18 at n = 100,000, up to a constant. R's K = 20 is in line with that.
5. **Tails.** The `mlt` vignette compares the asymptotic band with a model-based bootstrap band: they agree, except that the asymptotic one deteriorates near 0 and 1 [H20]. For cumulative probability models, theory also covers only a bounded range [LTZS23]. Document it.

Steps 2 and 3 are not in R. They follow from theorems, so they can be validated without R.

### 2.5 Residuals and calibration

| Residual | Definition | Under the true model | Source |
|---|---|---|---|
| Score | −∂ℓᵢ/∂α | mean 0 | R `mlt` |
| Probability-scale (PSR) | F(y) + F(y−) − 1; right-censored F(c); interval F(l) + F(u) − 1 | mean 0 if censoring is independent | [SLL16], [KSL24] |
| Randomised survival probability | S(t) for an event, U·S(c) if censored | uniform, also given x | [LWF21] |
| Surrogate (ordinal) | S − E(S given x) | mean 0, constant variance | [LZ18] |

- **PSR needs no new code for the logistic base.** There, −∂ℓ/∂α equals the PSR for exact, right-, left- and interval-censored rows. I derived this and checked it to 1e-7 (`05-psr-and-active-vcov.py`). One sentence in the docs of #119 is enough.
- **Randomised survival probabilities** are the best general plot residual with censoring. Plain Cox-Snell residuals lose their reference distribution. Use several draws; in small samples they look better than the model is.
- **A uniform PIT histogram is not enough.** It is an unconditional property, so a wrong interaction can hide behind it [GR23]. Plot the PIT per stratum or against x, as an ECDF, not as a histogram.
- **For ordinal models**, a flat difference of surrogates from two dichotomisations supports proportional odds [LZ18]. Double PIT residuals [Y24] are for discrete outcomes only.
- **A formal test.** Compare the ECDF of Y with the average fitted CDF and calibrate by parametric bootstrap [KD26]. It needs one refit per draw and meets the boundary caveat of 2.1. Later.

### 2.6 Order

- h and β barely react to a large order, because monotonicity regularises. In [HMB18] the Cox coefficients practically equal the partial-likelihood ones for M ≥ 10. In [THLHS20] M = 5 was worse than 10 for conditional CDFs and medians.
- The tutorial makes an exception: for expressions with h′, such as densities, "the order must be chosen in a data-driven way" [STH26].
- The probe confirms it. The same Gamma density at n = 1000 has coverage 0.558 at order 6 and 0.976 at order 10. At n = 50 the bias hides in the wide interval (0.998).
- So `confband(what="density")` and `"hazard"` need a warning in the docs and a recipe: refit at a higher order and compare, or choose the order by AIC. Published AIC use: a grid of orders in [GMG24].

### 2.7 Sparse strata, separation, collinearity

- Sablica, Hornik and Rusch show for categorical and ordinal models, stratum interactions included, that one linear program decides whether a finite MLE exists; further programs name the terms at fault [SHR26]. mltpy already uses HiGHS.
- Their result does not cover exact continuous data. There the danger is an unbounded density, as agent 08 found (D1: a stratum with one distinct value is reported `verified`).
- Bias-reducing scores keep cumulative-link estimates finite [K14]. This is another estimator and breaks R parity.
- I found nothing on collinearity in CTMs. For ordinal models, the `ordinal` package's tutorial uses the condition number of the Hessian, with a warning above 1e4 to 1e6. I saw this in a search excerpt only (unverified).

### 2.8 Reliable estimation

- I found no paper on the optimisers. The news is software: `mlt` 1.9-0 adds an active-set Newton method and tries all optimisers in turn (NEWS; agent 09).
- Location-scale models have an identification problem: with γ near 0 and a continuous x, location and scale compete, and adding a constant to x changes the fit [SKH23, eq. 5]. Advise centring x in the scaling docs.

### 2.9 Not for v0.7.0

- Nonparanormal adjusted marginal inference (NAMI) [DH26], its randomisation version [WBD26], joint marginal and heterogeneous effects [WH26] and nonparanormal likelihoods [H26] belong to `mmlt`, v0.8.0. What v0.7.0 can prepare is per-row scores on every path.
- Bayesian and penalised CTMs [CKK24, BWK26] need MCMC and priors.

## 3. Candidates for v0.7.0

| Name | What it is | R parity or new | Value: theme / JOSS | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| Simultaneous band | max-\|t\| band on h, optionally joint over strata | parity; joint version new | high / high | M: critical value, API | tails, active rows | R's critical values; coverage | v0.7.0 |
| Band for β(y) | contrast of h between two profiles, with the "is a constant inside?" reading | parity through `multcomp` | high / high | S once the band exists | low | `multcomp`; GBSG-2 example | v0.7.0 |
| Coverage study | pointwise, simultaneous and profile, with active rows and unequal strata | new | high / very high: none published | M: designs exist, compute time | may show weak spots | it is the validation | v0.7.0 |
| Order guidance | docs warning for density and hazard bands, refit-and-compare or AIC recipe | new | high / medium | S: docs, one example | low | probe above | v0.7.0 |
| Active-row documentation | say what intervals mean when rows bind, cite [MCHM22], fix the `vcov` docstring | new | high / medium | S: docs | low | probe above | v0.7.0 |
| Score residuals (#119) | shifting and scaling, on interactions | parity | high / medium | S | low | R `residuals.mlt` | v0.7.0 |
| Randomised survival / quantile residuals | plot residual for exact and censored rows, per stratum | new | high / high | S | randomness: needs a seed | uniform under the truth | v0.7.0 |
| Permutation score test | null-model score residuals against a covariate, optionally within strata | parity with `perm_test` | high / high | M | sign and centring conventions | R `tram`, `coin` | v0.7.0 |
| Monotone band limits, quantile bands | rearrange, then invert | new | medium / medium | S | low: theorems | coverage never falls | v0.7.0 if time, else later |
| MLE existence check | linear program for ordinal and censored strata | new | medium / medium | M: exact rows need another rule | false alarms | constructed separated data | with censored interactions, else later |
| Residual × residual test (GCM) | user supplies Ê(E given X) | parity without forests | medium / medium | S to M | misuse | R with `lm` | later |
| Conditional goodness-of-fit test | averaged CDF against ECDF, bootstrap | new | medium / medium | M: refits | boundary | size simulation | later |
| Boundary-corrected inference | shrinkage bootstrap or χ² mixture | new | medium / low | L: research | high | none in R | later |
| Bias-reduced estimation | adjusted scores | new | low / low | L | breaks parity | none in R | never |

## 4. Open questions for the maintainer

1. Should the coverage study go into the JOSS paper, or into the docs with a citation? I recommend docs and repository; JOSS papers are short.
2. Should `confint()` and `confband()` say when monotonicity rows are active? It would happen on almost every fit, so I recommend a documented result attribute, not a warning.
3. Should the default order of 6 stay for density and hazard bands? I recommend keeping it for R parity and adding the recipe.
4. May v0.7.0 contain methods that refit the model many times? The bootstrap test depends on it.

## 5. Bibliography

Level: **T** text read in the parts cited; **A** abstract or header read; **R** only the
bibliographic record. DOIs marked ✓ were checked at Crossref on 2027-01-01; titles,
authors and years agree (the year here is that of the issue; Crossref sometimes lists the earlier online year). Where a preprint is given, I read the preprint, not the journal version.

| Key | Reference | Level |
|---|---|---|
| BS26 | Bertinelli Salucci (2026). Asymptotic distribution of the likelihood ratio test statistic with inequality-constrained nuisance parameters. arXiv:2601.03909 | A, parts |
| BWK26 | Brachem, Wiemann, Kneib (2026). Bayesian Penalized Transformation Models: Structured Additive Location-Scale Regression for Arbitrary Conditional Distributions. *JCGS*, 10.1080/10618600.2026.2703269 ✓, arXiv:2404.07440 | T |
| CFG09 | Chernozhukov, Fernández-Val, Galichon (2009). Improving point and interval estimators of monotone functions by rearrangement. *Biometrika* 96(3):559–575, 10.1093/biomet/asp030 ✓, arXiv:0806.4730 | T (Prop. 3) |
| CFMW20 | Chernozhukov, Fernández-Val, Melly, Wüthrich (2020). Generic Inference on Quantile and Quantile Effect Functions for Discrete Outcomes. *JASA* 115(529):123–137, 10.1080/01621459.2019.1611581 ✓, arXiv:1608.05142 | T |
| CKK24 | Carlan, Kneib, Klein (2024). Bayesian Conditional Transformation Models. *JASA* 119(546):1360–1373, 10.1080/01621459.2023.2191820 ✓, arXiv:2012.11016 | T (§4) |
| CNPR22 | Cavaliere, Nielsen, Pedersen, Rahbek (2022). Bootstrap inference on the boundary of the parameter space, with application to conditional volatility models. *J. Econometrics* 227(1):241–263, 10.1016/j.jeconom.2020.05.006 ✓ | T (working paper 18-10) |
| CSSZHB26 | Chen, Sun, Sechidis, Zhang, Hothorn, Bornkamp (2026). Comparing Methods to Assess Treatment Effect Heterogeneity in General Parametric Regression Models. *Stat. Med.* 45(1–2):e70381, 10.1002/sim.70381 ✓, arXiv:2503.22548 | T (§2.4, §5) |
| DH26 | Dandl, Hothorn (2026). Nonparanormal adjusted marginal inference. *Biometrics* 82(2):ujag065, 10.1093/biomtc/ujag065 ✓, arXiv:2503.01657 | T |
| FS19 | Fang, Santos (2019). Inference on Directionally Differentiable Functions. *Rev. Econ. Stud.* 86(1):377–412, 10.1093/restud/rdy049 ✓, arXiv:1404.3763 | A |
| GMG24 | Ghosal, Matabuena, Ghosh (2024). Functional Time Transformation Model with Applications to Digital Health. arXiv:2406.19716 | T (parts) |
| GR23 | Gneiting, Resin (2023). Regression diagnostics meets forecast evaluation: conditional calibration, reliability diagrams, and coefficient of determination. *Electron. J. Stat.* 17(2):3226–3286, 10.1214/23-EJS2180 ✓, arXiv:2108.03210 | T (parts) |
| H20 | Hothorn (2020). Most Likely Transformations: The mlt Package. *JSS* 92(1), 10.18637/jss.v092.i01 ✓ | T (vignette of `mlt.docreg` 1.1-15) |
| H26 | Hothorn (2026). On nonparanormal likelihoods. *Peer Community J.* 6:e105, 10.24072/pcjournal.814, arXiv:2408.17346 | R |
| HBW08 | Hothorn, Bretz, Westfall (2008). Simultaneous Inference in General Parametric Models. *Biom. J.* 50(3):346–363, 10.1002/bimj.200810425 ✓ | T (vignette of `multcomp` 1.4-32) |
| HMB18 | Hothorn, Möst, Bühlmann (2018). Most Likely Transformations. *Scand. J. Stat.* 45(1):110–134, 10.1111/sjos.12291 ✓, arXiv:1508.06749 | T |
| HZ21 | Hothorn, Zeileis (2021). Predictive Distribution Modeling Using Transformation Forests. *JCGS* 30(4):1181–1196, 10.1080/10618600.2021.1872581 ✓; preprint "Transformation Forests", arXiv:1701.02110 | T (parts, preprint) |
| K14 | Kosmidis (2014). Improved Estimation in Cumulative Link Models. *JRSS B* 76(1):169–196, 10.1111/rssb.12025 ✓, arXiv:1204.0105 | A |
| KD26 | Kremling, Dikta (2026). Bootstrap-based goodness-of-fit test for parametric families of conditional distributions. *CSDA* 215:108289, 10.1016/j.csda.2025.108289 ✓, arXiv:2409.20262 | T (introduction) |
| KSL24 | Kawaguchi, Shepherd, Li (2024). Probability-scale residuals for event-time data. arXiv:2409.11385 | T (§2) |
| KSLHP25 | Kook, Saengkyongam, Lundborg, Hothorn, Peters (2025). Model-Based Causal Feature Selection for General Response Types. *JASA* 120(550):1090–1101, 10.1080/01621459.2024.2395588 ✓, arXiv:2309.12833 | T (§3.1, appendix B) |
| LM19 | Liao, Meyer (2019). cgam: An R Package for the Constrained Generalized Additive Model. *JSS* 89(5), 10.18637/jss.v089.i05 ✓, arXiv:1812.07696 | T (§2) |
| LTZS23 | Li, Tian, Zeng, Shepherd (2023). Asymptotic Properties for Cumulative Probability Models for Continuous Outcomes. *Mathematics* 11(24):4896, 10.3390/math11244896 ✓, arXiv:2206.14426 | T |
| LWF21 | Li, Wu, Feng (2021). Model diagnostics for censored regression via randomized survival probabilities. *Stat. Med.* 40(6):1482–1497, 10.1002/sim.8852 ✓, arXiv:1911.00198 | T |
| LZ18 | Liu, Zhang (2018). Residuals and Diagnostics for Ordinal Regression Models: A Surrogate Approach. *JASA* 113(522):845–854, 10.1080/01621459.2017.1292915 ✓, PMC6133273 | T |
| MCHM22 | Ma, Couturier, Heritier, Marschner (2022). Penalized likelihood estimation of the proportional hazards model for survival data with interval censoring. *Int. J. Biostat.* 18(2):553–575, 10.1515/ijb-2020-0104 ✓; preprint with another title, arXiv:1904.06789 | T (preprint) |
| MP19 | Montiel Olea, Plagborg-Møller (2019). Simultaneous confidence bands: Theory, implementation, and an application to SVARs. *J. Appl. Econometrics* 34(1):1–17, 10.1002/jae.2656 ✓ | A |
| SH23 | Sewak, Hothorn (2023). Estimating transformations for evaluating diagnostic tests with covariate adjustment. *SMMR* 32(7):1403–1419, 10.1177/09622802231176030 ✓, arXiv:2208.03679 | T (§2.4, §3) |
| SHR26 | Sablica, Hornik, Rusch (2026). The Geometry of Existence and Uniqueness of Maximum Likelihood Estimation in Categorical Response Models. arXiv:2610.08100 | T (parts) |
| SKH23 | Siegfried, Kook, Hothorn (2023). Distribution-Free Location-Scale Regression. *Am. Stat.* 77(4):345–356, 10.1080/00031305.2023.2203177 ✓, arXiv:2208.05302 | T |
| SLL16 | Shepherd, Li, Liu (2016). Probability-scale residuals for continuous, discrete, and censored data. *Can. J. Stat.* 44(4):463–479, 10.1002/cjs.11302 ✓, PMC5364820 | T |
| STH26 | Siegfried, Tamási, Hothorn (2026). Smooth transformation models for survival analysis: A tutorial using R. *SMMR* 35(5):980–997, 10.1177/09622802251414595 ✓, arXiv:2402.06428 | T |
| T26 | Tsyawo (2026). A Grid-Rate Condition for Valid Uniform Inference. arXiv:2605.12284 | A |
| THLHS20 | Tian, Hothorn, Li, Harrell, Shepherd (2020). An empirical comparison of two novel transformation models. *Stat. Med.* 39(5):562–576, 10.1002/sim.8425 ✓, PMC7537829 | T |
| WBD26 | Wüthrich, Baillie, Dandl (2026). Randomization-Based Nonparanormal Adjusted Marginal Inference. arXiv:2611.22542 | T |
| WH26 | Wüthrich, Hothorn (2026). Joint Estimation of Marginal and Heterogeneous Treatment Effects. arXiv:2605.23691 | A, parts |
| WML17 | Wang, Marriott, Li (2017). Asymptotic coverage probabilities of bootstrap percentile confidence intervals for constrained parameters. arXiv:1712.02469. The same authors' *Metrika* 85(7):809–831, 10.1007/s00184-021-00851-0 ✓, looks like the published version; I did not compare the texts | A |
| Y24 | Yang (2024). Double Probability Integral Transform Residuals for Regression Models with Discrete Outcomes. *JCGS* 33(3):787–803, 10.1080/10618600.2024.2303336 ✓, arXiv:2308.15596 | A |

**Records found, text not opened; nothing above rests on them:** McLain and Ghosh (2013),
10.1080/15598608.2013.772835; Andrews (2000), 10.1111/1468-0262.00114; Andrews (1997),
10.2307/2171880; Rothe and Wied (2013), 10.1080/01621459.2012.736903; Murray, Müller and
Turlach (2016), 10.1080/00949655.2016.1139582.

**Limits of this search.** "I found no …" rests on WebSearch, the arXiv API and Hothorn's
publication list, not on a systematic review. The supplement of [THLHS20], with the
coverage of conditional CDFs, was not available to me.

## 6. Probes

- `probes/05-active-constraint-coverage.py`, output `.out`: 18 designs, 1000 samples each. Two gamma designs first stopped on an input error of mine (a draw outside the support); I fixed the range and ran them again.
- `probes/05-psr-and-active-vcov.py`, output `.out`: the residual identity and the covariance order.
