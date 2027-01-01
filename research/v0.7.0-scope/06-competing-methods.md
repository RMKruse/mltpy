# 06: What competing methods can give mltpy

> **Corrected by the independent check** ([report 11](11-verification-sources.md)). Section 2.2: `anova(shift, interaction)` does not settle the question at the default order; see reports 03 and 10 (M5). Liesel-PTM also covers left and interval censoring. [D25] models the probability of being uncensored, not the censoring times.

Agent `lit-competing`. Sources opened 2026-12-31 and 2027-01-01. mltpy 0.6.0 at
`9d19150`; R 4.6.1, mlt 1.8.4. Probes: `probes/06-*` with their output beside them.

## 1. Summary

1. Most competing methods have nothing to transfer. Three small ideas fit v0.7.0.
2. **Quantile residuals** (from GAMLSS): one residual with a known law, for every
   base distribution.
3. **A band for the contrast of two profiles**, `h(y|x₁) − h(y|x₀)` (from distribution
   regression). R gives the same numbers through `multcomp::glht`.
4. **Quantile bands by inverting the simultaneous band.** No extra theory, no loss of
   coverage.
5. Calibration checks that ignore `x` mislead. In a probe, a model without `x` passed
   the usual in-sample PIT test in 95 % of samples.
6. Later: a bootstrap goodness-of-fit test, CRPS, randomised residuals for censored data.
7. Never: conformal prediction in the API, D-calibration, IPCW Brier scores, isotonic
   distributional regression, MCMC, neural flows.
8. For JOSS, "conditional distributions in Python" is taken. The open place is
   maximum likelihood with classical inference and certified convergence.

## 2. Findings

`u = F(y|x)` is the probability integral transform (PIT). Keys such as [DS96] refer to
section 6.

### 2.1 Quantile residuals: v0.7.0

- **Source.** [DS96] define `r = Φ⁻¹(F(y|x))`. These residuals are "exactly normal, apart
  from sampling variability in the estimated parameters".
- **For the user.** Plot `r` against each covariate. A trend shows a missing effect; a
  funnel shows a missing scale or interaction term. The worm plot [B07] is a detrended
  Q-Q plot of such residuals within bins of a covariate.
- **Today.** `residuals()` returns `score`, `cox-snell` and `deviance`, on shift models
  only (`src/mltpy/model.py:2304`). R's `residuals.mlt` returns only scores
  (`mlt_1.9-0/R/methods.R:124`). R's `plot.tram` draws a QQ plot of `u` and refuses
  censored data (`tram_1.4-8/R/plot.R:24,34`). So `u` has R parity and `r` does not.
- **Cost.** Small. #119 already needs `h`; `r` is one inversion on the smaller tail.
- **Validation without R.** Three identities:
  - normal base: `r = h(y|x)`;
  - normal base and order 1: `r = (y − μ̂)/σ̂`;
  - any base: `−log(1 − Φ(r))` is the Cox-Snell residual.

### 2.2 Calibration must be checked given `x`

- [GR23] call PIT and marginal calibration "unconditional facets of predictive
  performance". [H20, Lemma 2] prove that Kaplan-Meier, which ignores `x`, is
  asymptotically D-calibrated.
- [A97] and [RW13] test the conditional distribution. Both compare the empirical joint
  CDF of `(y, x)` with the one the model implies. Both take critical values from a
  bootstrap with refitting ([RW13, §2.3]), because fitting changes the null law.

**Probe** `06-calibration.py`: 400 samples, `n = 300`. The truth is an interaction CTM.
Bootstrap critical values pool one draw per sample [GPW13].
Entries are rejection rates at the 5 % level, so the first row should read 0.05.

| Fitted model | KS on `u`, textbook p | D-calibration, textbook p | KS on fresh data | Bootstrap KS | Bootstrap test given `x` (Cramér–von Mises) |
|---|---|---|---|---|---|
| interaction (correct) | 0.000 | 0.005 | 0.165 | 0.068 | 0.060 |
| shift only (wrong) | 0.220 | 0.615 | 0.542 | 0.990 | 1.000 |
| no `x` (wrong) | 0.052 | 0.388 | 0.378 | 0.807 | 1.000 |

- In-sample textbook p-values are useless: they never reject the correct model, and KS
  rejects a model that ignores `x` in only 5 % of samples (D-calibration in 39 %).
- On fresh data they reject the correct model too often (0.165), because the fitted
  parameters are not the true ones.
- The bootstrap repairs both. Conditioning on `x` gives the power.

**Cost of the bootstrap test.** One draw needs a refit and `n²` evaluations of `F`. For
999 draws at `n = 300` I estimate one minute on an idle core, from the run time of the
calibration probe. Measured on the loaded machine: about ten minutes (`06-gof-cost.py`).

**One obstacle.** `simulate()` puts all fitted mass outside `[a, b]` on the end points.
With `support = range(y)` the mass above `b` was 0.021 at `x = 1` (`06-crps.py`).
Bootstrap samples then contain ties at `b`. A test needs a rule for this first.

**Verdict: later.** v0.7.0 already answers the main question with
`anova(shift, interaction)`. Document the residual plots, and warn against the textbook
KS p-value. R has a parametric bootstrap, `paraboot`, but does not export it
(`mlt_1.9-0/R/sample.R:70`).

### 2.3 Bands: contrasts and quantiles are the gain

**The construction is settled.** The sup-t band is asymptotically narrower than
Bonferroni and projection bands, also in nonlinear models [MP19]. It needs draws from
`N(0, Σ̂)` and one quantile (their Algorithm 1), and allows a singular `Σ̂`. R's
`confband` is the same band (`mlt_1.8-4/R/confband.R`). Report 01 covers it.

**(a) Contrast band: v0.7.0.**

- [CFM13, Algorithm 3] build uniform bands for *effects* and use them to test "no
  effect" or dominance. [HMB18, Fig. 4B] do it for a CTM: a band for the time-varying
  log-hazard ratio checks proportional hazards.
- This is the central question for an interaction model: does the effect of `x` depend
  on `y`? If a horizontal line fits inside the band, a shift model is not contradicted.
- On the `trafo` scale the contrast is linear in `θ`. Its Jacobian is the difference of
  two design rows.
- **Probe** `06-contrast-fit.py`, `06-contrast.R` (two groups, `n = 400`, 20 grid points).
  At the same `θ`, mltpy and `multcomp::glht` agree to 8e-15 in the estimate and
  1.4e-11 in the standard error. The critical value is 2.595 in numpy (0.04 s) and
  2.596 and 2.601 in two R calls, which are themselves Monte Carlo.

**(b) Quantile band: v0.7.0, once the simultaneous band exists.**

- [CFMW20, Theorem 1]: if `[L, U]` covers `F` everywhere with probability `p`, then
  `[U⁻¹, L⁻¹]` covers the quantile function with probability `p`. The limits must first
  be made monotone, which only narrows the band.
- R `mlt` has no quantile band.
- **Probe** `06-quantile-band.py` (600 samples, `n = 400`): the band for `h` covered in
  0.982 of samples, the inverted band in 0.988. It never missed when the first covered.
- Their band for the *difference* of quantile functions (Theorem 2) is conservative: it
  covered in 1.000. Leave it for later.

**(c) Coverage of our own bands.** `06-coverage.py` and `06-coverage-interior.py`: 600
samples each at `n` = 100, 400 and 1600; the target is 0.95 for the whole curve.

| Band | Whole curve covered (range over both probes) |
|---|---|
| pointwise | 0.80 to 0.90 |
| sup-t | 0.965 to 0.993 |

- A pointwise band is not a band for the curve. This is the argument for the
  simultaneous one.
- The sup-t band is slightly conservative here. Every fit had a binding monotonicity
  constraint. The theory of [MP19] assumes an interior parameter (supplement,
  Assumption 1), so it does not cover this case.
- A bootstrap is no cure: [A00] shows that it is inconsistent on the boundary.

### 2.4 Conformal prediction: not in the API

- **Source.** Split distributional conformal prediction [CWZ21, Algorithm 2]. It uses
  `|u − ½|` as score and accepts any CDF estimator.
- **Gain.** Exact *marginal* coverage of prediction intervals, even for a wrong model.
  Exact *conditional* coverage is impossible without assumptions [B21].
- **Cost.** About eight lines around `predict()`.
- **Validation without R.** The coverage follows `Beta(k, n_cal + 1 − k)` exactly.
- **Probe** `06-conformal.py` (300 samples, 199 calibration points, nominal 0.90):

| Fit | Conformal: overall | by third of `x` | Plain CTM interval: overall | by third of `x` |
|---|---|---|---|---|
| interaction | 0.898 | 0.902 / 0.896 / 0.895 | 0.890 | 0.894 / 0.889 / 0.888 |
| shift only | 0.899 | 0.999 / 0.950 / 0.748 | 0.895 | 0.998 / 0.947 / 0.739 |
| no `x` | 0.900 | 0.998 / 0.952 / 0.750 | 0.893 | 0.998 / 0.947 / 0.735 |

- Conformal calibration adds up to one point. It leaves the wrong models at 0.75 where
  the variance is large. The interaction term repairs that; conformal prediction does not.
- **Verdict: never in the API**, one notebook at most. MAPIE [C23] serves this need. The
  table is a good argument for the paper.

**Censored versions: never.** All give a one-sided lower bound with marginal coverage.

- [CLR23] and [G24] need the censoring time of every unit.
- [D25] and [SS25] drop that, but need a model of the censoring.

### 2.5 Proper scores

**Log score: exists, document it.**

- [R22] prove that the right-censored log-likelihood is proper. They show that
  time-dependent concordance, the integrated Brier score and survival-CRPS are not.
- [Z26] limit this: with a cure fraction or finite follow-up the censored log score can
  be improper. In their simulations it behaved as proper.
- `score(y, X)` returns it (`src/mltpy/model.py:1944`), also on new data.
- **Small defect found** (`06-score-nan.py`): in 1 of 300 samples `score()` on new data
  raised `InfeasibleParameterError: log_likelihood returned nan`. The new point lay in a
  flat part of `h`, where rounding made `h'` equal −1.4e-16 instead of 0. The density
  there is zero, so the score is `−∞`. The message blames the fit instead.

**CRPS: later.**

- [GR07, eq. 20–21]. It is in the units of `y` and compares a CTM with quantile or
  ensemble forecasts.
- `06-crps.py`: quadrature over the support agrees with the Gaussian closed form to
  3.5e-14 (0.2 ms per observation), and with 1e5 simulated draws to 0.006.
- The integral covers the whole line, but the CTM is defined on `[a, b]`. The mass
  outside (0.021 above) has no defined contribution. This needs a decision first.

**IPCW Brier score: never.** It is not proper in general [R22, Z26] and is invalid when
covariates identify the censoring time [KB19]. scikit-survival [SKS] and SurvivalEVAL
[Q24] offer it.

### 2.6 Calibration under censoring

- **D-calibration [H20]: never.** Ten bins and a χ² test. It is marginal (2.2), and
  spreading censored subjects over the bins is "boosting the p-value" (Appendix B.5).
  SurvivalEVAL has it.
- **Randomised survival probabilities [LWF21]: with censored interactions.** For a row
  censored at `c`, draw uniformly from `(0, S(c|x))`. The result is exactly uniform
  *given `x`* under the true model, so 2.1 carries over. Cost: small, plus a
  `random_state`. Validation: the uniformity is exact at the true `θ`.

### 2.7 Methods with nothing to transfer: never

| Method | Why not | What remains |
|---|---|---|
| GAMLSS [RS05] | Needs a named family with a predictor per parameter | Its residuals (2.1) |
| Quantile, distribution regression [CFM13] | Fitted level by level; curves can cross and need rearrangement | Effect and quantile bands (2.3) |
| Isotonic distributional regression [HZG21] | Needs an order on the covariates; no parameters to test | A benchmark, as its authors recommend |
| Deep transformation models, flows [SHD20, BHR21, K24, A23] | TensorFlow or PyTorch; the uncertainty shown in [K24] is a bootstrap | Nothing |
| Bayesian CTMs [CKK24, BWK26, BK26] | NUTS or variational inference, smoothness priors | Nothing without penalties |

### 2.8 Two results a reviewer may quote

- [CKK24, §4.2]: at `n = 100`, pointwise 95 % MLT intervals for nonlinear shift effects
  miss their level. The intervals came from a parametric bootstrap.
- [BWK26, Table 1]: the frequentist transformation location-scale model covers the
  conditional CDF with 0.67 at nominal 0.90. The intervals were bootstrapped, and the
  data came from a different model class. So this says nothing about Wald bands in a
  correct model.
- mltpy should publish its own coverage table with the bands (2.3c is a start).

## 3. Arguments for the statement of need

JOSS asks what problem is solved, for whom, and why a new tool instead of a
contribution to an existing one [JOSS]. The paper may have 750 to 1750 words.

**A CTM is the better choice when**

1. The whole conditional distribution matters and no family is known. The transformation
   function replaces the family and is estimated [SKH23].
2. One coherent distribution is needed. One likelihood gives CDF, density, quantiles and
   hazard, and quantiles cannot cross [HMB18, §6].
3. Data are censored or truncated. The exact likelihood handles both [HMB18]. mltpy does
   this on shift models; interactions accept exact data only today.
4. The question is a hypothesis: does `x` shift the distribution, or change its shape?
   Shift, scale and interaction models are nested, so tests and bands answer it.
5. Coverage must hold for each `x`, not on average (table in 2.4).

**It is not the better choice when**

1. Only a mean or a few quantiles matter. Least squares or quantile regression is simpler.
2. Effects are wanted on the mean and standard deviation of `y`. The predictors of a
   transformation model "are not generally" these [BK26]. Use GAMLSS or a penalised
   transformation model.
3. A known family fits. Then the parametric model uses the data better (own judgement).
4. There are many covariates, smooth terms, images or text. mltpy has no penalties.
   Use boosting, forests or a deep model.
5. The response has mass points. Distribution regression handles them "without any
   special adjustment" [CFM13, §3.1].
6. The sample is small and the interaction basis rich. Constraints bind and priors help.
7. Predictions are needed outside the support.
8. Only marginal, assumption-free coverage counts. Use conformal prediction.

**Evidence to use with care.** In [HMB18, §5] an MLT was closer to the truth than GAMLSS
and a kernel estimator at `N = 200`. The authors give the reason: the true
transformation function was simple in that design.

**State of the field in Python** (pages read; report 07 has the full landscape):

| Package | Covers | Not found on the pages read |
|---|---|---|
| statsmodels [SM] | `QuantReg`, `OrderedModel`, `PHReg` | GAMLSS, transformation models |
| lifelines [DP19], scikit-survival [SKS] | survival models and metrics | not checked beyond metrics |
| ondil [HBZ26] | online GAMLSS, CRPS | standard errors, censoring |
| Liesel-PTM [BWK26] | Bayesian location-scale transformation models, right-censoring guide | maximum likelihood; no PyPI install (Git, Python 3.13) |
| zuko [ZK] | Bernstein flows in PyTorch, bounded to [−5, 5] | inference |

**Suggested claim.** "Maximum-likelihood conditional transformation models in Python, with
classical inference, checked against R, and with a convergence certificate for every
fit." Do not claim to be the only transformation model package in Python.

## 4. Candidates

Effort: S is days, M is one or two weeks.

| Name | What it is | R parity or new | Value: theme / JOSS | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| Quantile residuals | `residuals(type="quantile")`, shift and interaction | `u`: R's QQ-PIT plot; `r`: new | high / medium | S: one line after #119, tail handling | Users run a KS test on them; warn | Three identities (2.1) | **v0.7.0** |
| Contrast band | Simultaneous band for `h(y│x₁) − h(y│x₀)` | parity through `multcomp::glht` | high / high | S after the simultaneous band | Binding constraints: conservative | `glht`, shown to 1e-11 | **v0.7.0** |
| Quantile band | Invert the simultaneous band | new | high / medium | S after the simultaneous band | Limits infinite near the support ends | Theorem 1: coverage equals that of the `h` band | **v0.7.0** |
| Coverage study | Published table for all bands | new | high / high | S: a minute per setting | Could show weak spots | Known truth | **v0.7.0** |
| Log score documentation | Say that `score()` is a proper score; fix the `nan` message | n/a | medium / medium | S | none | [R22]; zero-density test | **v0.7.0** |
| Randomised quantile residuals | 2.1 for censored rows | new | medium / medium | S | Random output needs a seed | Exact uniformity at true `θ` | v0.7.0 if censored interactions enter, else later |
| Bootstrap goodness-of-fit test | Cramér–von Mises given `x` | new; R's `paraboot` is not exported | high / medium | M: refits, mass outside the support | Slow; `n²` evaluations | Size and power, as in 2.2 | later |
| CRPS | Quadrature over the support | new | low / medium | S, plus the tail decision | Undefined mass outside `[a, b]` | Gaussian closed form | later |
| Quantile-effect band | Band for `Q(p│x₁) − Q(p│x₀)` | new | medium / low | S | Very conservative | Coverage | later |
| Conformal intervals | Split conformal wrapper | new | low / low | S | Read as conditional coverage | Beta law | never (notebook at most) |
| Conformal survival bounds | One-sided bounds under censoring | new | low / low | M: censoring model | Extra assumptions | Simulation | never |
| D-calibration, IPCW Brier | Survival metrics | new | low / low | S | Misleading | n/a | never |
| IDR, MCMC, neural flows | Other model classes | new | none / low | L or new dependencies | Scope | n/a | never |

## 5. Open questions for the maintainer

1. Contrast band: a `reference=` argument of `confband()`, or a method of its own?
2. Should `confband()` stay pointwise by default when the simultaneous band arrives? R's
   default is simultaneous.
3. How should fitted mass outside `[a, b]` count, in `simulate()` and in a CRPS?
4. Should `score()` return `−inf` or raise when a new point has zero density?

## 6. Bibliography

All entries were opened. "Text" means the full text was downloaded and searched at the
cited places, not read end to end. "Page" means only the landing or documentation page.
DOIs were checked against Crossref.

- [A97] Andrews, D. W. K. (1997). A Conditional Kolmogorov Test. *Econometrica* 65(5),
  1097–1128. doi:10.2307/2171880. Abstract of Cowles paper 1111R (a scan).
- [A00] Andrews, D. W. K. (2000). Inconsistency of the Bootstrap when a Parameter Is on
  the Boundary of the Parameter Space. *Econometrica* 68(2), 399–405.
  doi:10.1111/1468-0262.00114. Page; the claim rests on the title.
- [A23] Arpogaus, M., Voss, M., Sick, B., Nigge-Uricher, M., Dürr, O. (2023). Short-Term
  Density Forecasting of Low-Voltage Load Using Bernstein-Polynomial Normalizing Flows.
  *IEEE Trans. Smart Grid* 14(6), 4902–4911. doi:10.1109/TSG.2023.3254890;
  arXiv:2204.13939. Title page.
- [B07] van Buuren, S. (2007). Worm plot to diagnose fit in quantile regression.
  *Statistical Modelling* 7(4), 363–376. doi:10.1177/1471082X0700700406. Text.
- [B21] Foygel Barber, R., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2021). The limits
  of distribution-free conditional predictive inference. *Information and Inference*
  10(2), 455–482. doi:10.1093/imaiai/iaaa017; arXiv:1903.04684. Text.
- [BHR21] Baumann, P. F. M., Hothorn, T., Rügamer, D. (2021). Deep Conditional
  Transformation Models. *ECML PKDD 2021*, LNCS 12977, 3–18.
  doi:10.1007/978-3-030-86523-8_1; arXiv:2010.07860. Text.
- [BK26] Brachem, J., Kneib, T. (2026). Reconciling Interpretability with
  Covariate-Dependent Shape Flexibility in Penalized Transformation Models for
  Distributional Regression. arXiv:2609.02662v2. Text.
- [BWK26] Brachem, J., Wiemann, P. F. V., Kneib, T. (2026). Bayesian Penalized
  Transformation Models. arXiv:2404.07440v5. Text. Library page:
  liesel-devs.github.io/liesel-ptm.
- [C23] Cordier, T., Blot, V., Lacombe, L., Morzadec, T., Capitaine, A., Brunel, N. (2023).
  Flexible and Systematic Uncertainty Estimation with Conformal Prediction via the MAPIE
  library. *PMLR* 204, 549–581. Page.
- [CFM13] Chernozhukov, V., Fernández-Val, I., Melly, B. (2013). Inference on
  Counterfactual Distributions. *Econometrica* 81(6), 2205–2268. doi:10.3982/ECTA10582;
  arXiv:0904.0951v6. Text.
- [CFMW20] Chernozhukov, V., Fernández-Val, I., Melly, B., Wüthrich, K. (2020). Generic
  Inference on Quantile and Quantile Effect Functions for Discrete Outcomes. *JASA*
  115(529), 123–137. doi:10.1080/01621459.2019.1611581; arXiv:1608.05142v5. Text.
- [CKK24] Carlan, M., Kneib, T., Klein, N. (2024). Bayesian Conditional Transformation
  Models. *JASA* 119(546), 1360–1373. doi:10.1080/01621459.2023.2191820;
  arXiv:2012.11016v3. Text.
- [CLR23] Candès, E., Lei, L., Ren, Z. (2023). Conformalized survival analysis. *JRSS B*
  85(1), 24–45. doi:10.1093/jrsssb/qkac004; arXiv:2103.09763. Text.
- [CWZ21] Chernozhukov, V., Wüthrich, K., Zhu, Y. (2021). Distributional conformal
  prediction. *PNAS* 118(48), e2107794118. doi:10.1073/pnas.2107794118;
  arXiv:1909.07889v3. Text.
- [D25] Davidov, H., Feldman, S., Shamai, G., Kimmel, R., Romano, Y. (2025). Conformalized
  Survival Analysis for General Right-Censored Data. *ICLR 2025*. Text.
- [DP19] Davidson-Pilon, C. (2019). lifelines: survival analysis in Python. *JOSS* 4(40),
  1317. doi:10.21105/joss.01317. Page.
- [DS96] Dunn, P. K., Smyth, G. K. (1996). Randomized Quantile Residuals. *J. Comput.
  Graph. Statist.* 5(3), 236–244. doi:10.1080/10618600.1996.10474708. Preprint text.
- [G24] Gui, Y., Hore, R., Ren, Z., Foygel Barber, R. (2024). Conformalized survival
  analysis with adaptive cut-offs. *Biometrika* 111(2), 459–477.
  doi:10.1093/biomet/asad076; arXiv:2211.01227v3. Abstract.
- [GPW13] Giacomini, R., Politis, D. N., White, H. (2013). A Warp-Speed Method for
  Conducting Monte Carlo Experiments Involving Bootstrap Estimators. *Econometric Theory*
  29(3), 567–589. doi:10.1017/S0266466612000655. Abstract page,
  which does not describe the procedure; one pooled draw per sample is from memory.
- [GR07] Gneiting, T., Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction,
  and Estimation. *JASA* 102(477), 359–378. doi:10.1198/016214506000001437. Text.
- [GR23] Gneiting, T., Resin, J. (2023). Regression diagnostics meets forecast evaluation.
  *Electron. J. Statist.* 17(2), 3226–3286. doi:10.1214/23-EJS2180; arXiv:2108.03210v3.
  Text.
- [H20] Haider, H., Hoehn, B., Davis, S., Greiner, R. (2020). Effective Ways to Build and
  Evaluate Individual Survival Distributions. *JMLR* 21(85), 1–63. arXiv:1811.11347v1.
  Text; lemma and appendix numbers follow the arXiv version.
- [HBZ26] Hirsch, S., Berrisch, J., Ziel, F. (2026). Online Distributional Regression.
  arXiv:2407.08750, version of 14 January 2026. Abstract; ondil 0.4.8 page on PyPI.
- [HMB18] Hothorn, T., Möst, L., Bühlmann, P. (2018). Most Likely Transformations.
  *Scand. J. Statist.* 45(1), 110–134. doi:10.1111/sjos.12291; arXiv:1508.06749v4. Text;
  section numbers follow arXiv.
- [HZG21] Henzi, A., Ziegel, J. F., Gneiting, T. (2021). Isotonic Distributional
  Regression. *JRSS B* 83(5), 963–993. doi:10.1111/rssb.12450; arXiv:1909.03725v3. Text.
- [JOSS] JOSS paper format, joss.readthedocs.io/en/latest/paper.html. Page.
- [K24] Kook, L., Baumann, P. F. M., Dürr, O., Sick, B., Rügamer, D. (2024). Estimating
  Conditional Distributions with Neural Networks Using R Package deeptrafo. *J. Stat.
  Softw.* 111(10), 1–36. doi:10.18637/jss.v111.i10; arXiv:2211.13665v3. Text.
- [KB19] Kvamme, H., Borgan, Ø. (2019). The Brier Score under Administrative Censoring:
  Problems and Solutions. arXiv:1912.08581v1. Abstract.
- [LWF21] Li, L., Wu, T., Feng, C. (2021). Model diagnostics for censored regression via
  randomized survival probabilities. *Statistics in Medicine* 40(6), 1482–1497.
  doi:10.1002/sim.8852; arXiv:1911.00198. Text.
- [MP19] Montiel Olea, J. L., Plagborg-Møller, M. (2019). Simultaneous confidence bands:
  Theory, implementation, and an application to SVARs. *J. Appl. Econometrics* 34(1),
  1–17. doi:10.1002/jae.2656. Text and supplement.
- [Q24] Qi, S., Sun, W., Greiner, R. (2024). SurvivalEVAL. *Proc. AAAI Symposium Series*
  2(1), 453–457. doi:10.1609/aaaiss.v2i1.27713. Package page, 0.10.3.
- [R22] Rindt, D., Hu, R., Steinsaltz, D., Sejdinovic, D. (2022). Survival Regression with
  Proper Scoring Rules and Monotonic Neural Networks. *PMLR* 151, 1190–1205.
  arXiv:2103.14755v2. Text.
- [RS05] Rigby, R. A., Stasinopoulos, D. M. (2005). Generalized Additive Models for
  Location, Scale and Shape. *JRSS C* 54(3), 507–554.
  doi:10.1111/j.1467-9876.2005.00510.x. Abstract page.
- [RW13] Rothe, C., Wied, D. (2013). Misspecification Testing in a Class of Conditional
  Distributional Models. *JASA* 108(501), 314–324. doi:10.1080/01621459.2012.736903.
  Text of IZA DP 6364.
- [SHD20] Sick, B., Hothorn, T., Dürr, O. (2020). Deep transformation models.
  arXiv:2004.00464v1. Text.
- [SKH23] Siegfried, S., Kook, L., Hothorn, T. (2023). Distribution-Free Location-Scale
  Regression. *The American Statistician* 77(4), 345–356.
  doi:10.1080/00031305.2023.2203177; arXiv:2208.05302v4. Abstract and introduction.
- [SKS] scikit-survival, metrics API page.
- [SM] statsmodels, API reference page.
- [SS25] Sesia, M., Svetnik, V. (2025). Doubly Robust Conformalized Survival Analysis with
  Right-Censored Data. arXiv:2412.09729v2. Abstract.
- [Z26] Zobolas, J., Sonabend, R., De Bin, R., Piller, J., Kopper, P., Burk, L., Bender, A.
  (2026). When Are Scoring Rules Proper? Bridging Theory and Practice in Survival Model
  Evaluation. arXiv:2212.05260v4 (21 July 2026). Abstract and section 4. Earlier versions
  had another title and first author.
- [ZK] zuko, API page of `zuko.flows.polynomial.BPF`.

**Not opened, so not used as evidence:** Graf et al. (1999) and Gerds & Schumacher (2006)
on IPCW Brier scores; van Buuren & Fredriks (2001), the first worm plot paper. Kneib,
Silbersdorff & Säfken (2023), a review of the same field, was read only as an abstract.
