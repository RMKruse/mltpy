# 01: R inference and diagnostics on interacting models

> **Corrected by the independent check** ([report 10](10-verification-code.md)). Section 2.1: scaled `tram` fits do not stop in general. After `as.mlt()`, 9 of 11 return the same silently wrong band (R2). Section 2.4: the `vcov()` of scaled `tram` fits is usable; it equals the active-set covariance to three digits. The defects are the asymmetric Hessian and the inconsistency with unscaled fits (R5).

mltpy at `9d19150`; R 4.6.1, mlt 1.8.4, tram 1.4.7, multcomp 1.4.32, mvtnorm 1.4.2.
Probes and their output: `probes/01-*`.

## 1. Summary

1. `confband.mlt` is a simultaneous Wald band for `h` on `K = 20` grid points. With R's critical value passed in, mltpy's existing Jacobian and `delta_method_variance` match it to 1e-15.
2. The critical value needs no `mvtnorm`. A radial-spherical integral with numpy/scipy gives it to about 5e-4, in 0.06 s. R's own value varies more from call to call (sd up to 4e-3).
3. A pointwise 95 % band covers the whole curve in only 75 to 84 % of simulated samples; the simultaneous one in 95.5 to 97.3 %.
4. `residuals.mlt` works on every interacting model. mltpy's score helper gives the same values at R's θ, to 5e-15.
5. R is broken in places that matter for parity: `confband()` ignores `level` and is silently wrong on scaled `mlt()` fits; scaled interacting models cannot predict, simulate or plot; `vcov()` of scaled `tram` fits is contaminated by the solver's penalty.
6. mltpy's interaction path lacks residuals, bands, profile intervals, censored data and an extra shift block. Without the last two, most stratified `tram` models cannot be fitted.

## 2. Findings

`confband.R`, `methods.R`, `predict.R`, `plot.R` and `sample.R` are identical in mlt
1.8-4 and 1.9-0 (`diff`), so the R defects below exist in the current CRAN code too.

### 2.1 `confband.mlt`

Algorithm (mlt 1.8-4 `R/confband.R:5-37`):

1. Take one row of `newdata` and the grid `mkgrid(object, n = K)`, equally spaced over the support.
2. `X = model.matrix(model, grid)`, `est = Xθ`, `se = sqrt(diag(XVXᵀ))`.
3. `c = qmvt(level, df = 0, corr = cov2cor(XVXᵀ), tail = "both.tails")`, through `multcomp::adjusted_calpha()` (multcomp 1.4-32 `R/pqfunctions.R:71-85, 242`).
4. With `cheat > K`, keep `c` and evaluate on `cheat` points.
5. `type` is `trafo`, `distribution`, `survivor` or `cumhazard`: the three columns are transformed. There is no density, hazard or quantile band.

This recipe reproduces R to 9e-16 on `bs⊗bs` and `onehot⊗bs` (`01-r-confband.R`).
The correlation matrix has rank `order + 1` (4 of 20), not `K`.

Defects in R, each measured in `01-r-confband.R` or `01-r-confband-scaled.R`:

| Defect | Evidence |
|---|---|
| `level` is not passed on (`confband.R:25-26`); the band is always 95 % | width 0.4404 at level .50, .95 and .99 |
| Several rows: `cheat` is replaced by `K` | 5 grid points per curve instead of 40 |
| Several rows: a list, one `c` per row, no joint coverage | `confband.R:13-18` |
| `survivor`: `lwr` and `upr` are not swapped | `lwr > upr` at 5 of 5 points |
| Scaled `mlt()` fits: no error, but the estimate is `Xθ`, not `h` | off by 1.11 and 1.24 at `z = 1.5`; also without interaction (0.95) |
| Scaled `tram` fits: error | "Covariance matrix not positive semidefinite" |
| `tram` objects without `as.mlt()`: error | "'ncol(linfct)' is not equal to ..." |

`plot.tram(confidence = "band")` calls the same function and inherits the `level` defect.
ADR 0003 and #121 say that R refuses scaled bands. That holds for `tram` fits only.

### 2.2 The critical value with numpy/scipy

Nine cases: `K` = 5, 20, 50; rank 4 to 7 (`01-r-calpha-export.R`, `01-py-calpha.py`).
The reference is `pmvnorm` with 2e6 points and `uniroot`. Its cdf error is up to
1e-4, which is roughly 5e-4 in `c`.

| Method | Worst abs(mean − ref) | Worst sd between seeds | Time per call |
|---|---|---|---|
| R default `qmvt` | 1.2e-3 | 4.0e-3 | not timed |
| `multivariate_normal.cdf(lower_limit=)` and a root search | 9.5e-4 | 8.4e-4 | 0.01 to 6.8 s |
| Monte Carlo max abs(Z), 1e6 draws | 1.3e-3 | 3.0e-3 | 0.03 to 0.07 s |
| Radial-spherical, 2^12 Sobol points | 1.7e-3 | 2.5e-3 | 0.004 s |
| Radial-spherical, 2^16 Sobol points | 5.4e-4 | 2.4e-4 | 0.02 to 0.06 s |

**Radial-spherical integral.** Write `Z = T u` with `T` the unit rows and
`u = r v`, `v` uniform on the sphere. Then
`P(max|Z| ≤ c) = E_v F_{χ²_rank}(c² / max_i (t_iᵀv)²)`. This is identity (1.5) of
Sun & Loader (1994). It accepts the singular correlation, is smooth in `c`, and is
deterministic for a fixed seed. For joint bands over several strata it stays usable:
sd 9e-4 at rank 12 and 1.9e-3 at rank 40, checked against the exact product rule for
independent strata (`01-py-calpha-rank.py`).

**One-dimensional bound.** The tube formula
`α = (κ₀/π)·exp(−c²/2) + 2(1 − Φ(c))` (Sun & Loader 1994, eq. 2.1, an upper bound for
α) covers the whole continuous curve without a grid or random numbers. It lies 0.008
above the value for a 2001-point grid. R's `K = 20` lies 0.008 to 0.026 below that
value, so R's band is slightly too narrow between its grid points.

**Tolerances a test can meet:**

- band endpoints with R's `c` passed in: `rtol = 1e-6`, the repo standard;
- own `c` against a high-precision R fixture: `atol = 1.5e-3`;
- own `c` against one default `qmvt` call: `atol = 0.015`.

**Coverage** of the whole `trafo` curve, 1000 samples each (`01-py-coverage.py`,
Monte Carlo se at most 0.014, no unverified fit):

| Design | Pointwise | Simultaneous, K = 20 | Tube | Joint over 3 strata |
|---|---|---|---|---|
| unscaled, n = 400 | 0.824 | 0.969 | 0.973 | 0.963 |
| unscaled, n = 4000 | 0.747 | 0.955 | 0.959 | 0.965 |
| scaled, n = 400 | 0.835 | 0.973 | 0.973 | 0.969 |

For scaled fits, where R is no reference, this simulation is the validation route.

### 2.3 `residuals.mlt`

`what = "shifting"` (default) is `w_i·(−∂ℓ_i/∂α)`, with the intercept `α` added to
the final `h`, outside the scale factor. A hand calculation agrees to 5e-15 on
unscaled and scaled `bs⊗bs` (`01-r-residuals.R`):

- exact `−ψ(h)`; right `f/S`; left `−f/F`; interval `−(f_u − f_l)/(F_u − F_l)`;
- left truncation at `t` subtracts `f(t)/S(t)`;
- weights multiply; rows with weight 0 stay in the vector as 0.

The sum at the MLE is about 0 unscaled (3e-4) but not scaled (2.01 and 0.35), as #119 says.

`what = "scaling"` is the score of an intercept in the log-scale term: `½w(−ψ(h)·h − 1)`
on exact rows. It sums to about 0 on scaled fits as well, so it is a better check
there. mltpy has no counterpart; its helpers give R's values to 5e-15.

R defects:

- **`newdata` drops the fit's offset and weights.** Passing the training data as `newdata` changes residuals by up to 5.5, and `logLik` from −604.1 to −289.4.
- **`what = "scaling"` is wrong on a fit with a shift but no scale term.** The `scale_shift` test is inverted (`methods.R:147`). The same model with `γ = 0` gives values that differ by 0.19; the term `ψ·xβ/2` explains the difference to 2e-16.

Other diagnostics: `estfun` (the negative score), PIT and Cox-Snell values through
`predict(type = "distribution" | "cumhazard")`, and the QQ-PIT plot of `plot.tram`,
which refuses censored responses. R has no Cox-Snell or deviance residual function.

### 2.4 Other methods

Ten models: `ctm` with `bs⊗bs` and `onehot⊗bs`, `BoxCox` and censored `Coxph` with
strata, with and without shift and scale (`01-r-methods.R`).

| Method | Unscaled | Scaled |
|---|---|---|
| `Hessian` | right (4e-11 against a numerical Jacobian) | see below; `parm` is ignored (5 to 10 % off at 1.05·θ̂) |
| `estfun`, `sandwich`, `vcovCL`, `AIC`, `BIC`, `summary` | work | work, on that Hessian |
| `confint` (Wald) | works; error on a `tram` without shift | works |
| `profile`, `confint(profile)` | `tram` coefficients only, no `mlt` method | works, γ included |
| `predict`, `simulate`, `plot` | work | error: "'length = 2' in coercion to 'logical(1)'" |
| `score_test` (run without its interval) | works | works |
| `PI` | works | refused by design |
| `anova` | no method | no method |

- **LR test.** R's only built-in one is in `summary.tram`: the full model against the model without shift and scale. mltpy's `anova()` docstring says "Mirrors R's `anova.mlt`" (`model.py:4272`), which does not exist in mlt 1.8-4.
- **Scaled `tram` Hessian.** `tram` sets `scaleparm = FALSE` for scaled models, and `Hessian()` then returns alabama's matrix (`mlt.R:561-566`). That is the Jacobian of the augmented-Lagrangian gradient (`alabama/R/auglag.R:323`), penalty included. With a monotonicity row active it is wrong by a factor of 1800 to 3700 and strongly asymmetric. One baseline SE was 0.80 instead of 1.22; the SEs of γ and β moved by at most 0.5 % (`01-r-scaled-hessian.R`). This explains the asymmetry noted in ADR 0003.
- **Censored `Hessian` is all NaN** when one right-censored row has `F(h) = 1` in double precision, here at `h = 3.91` under the Cox base (`01-r-hessian-nan.R`). `vcov` then returns without an error, and `profile` stops. It is not specific to strata: R divides by `F(∞) − F(h)` instead of using `S`.

### 2.5 What mltpy's interaction path lacks

Run on `bs⊗bs` and `onehot⊗bs`, unscaled and scaled (`01-py-interaction.py`). All four
fits are verified and agree with R's log-likelihood within 2.1e-6.

| Feature | Unscaled | Scaled | R |
|---|---|---|---|
| `residuals()`, three types | refused | refused | score only |
| `confband()` | refused | refused | unscaled only |
| simultaneous band | absent, on shift models too | absent | unscaled only |
| scaling residual | absent, on shift models too | absent | yes |
| `confint(type="profile")` | refused: refits cannot pin | refused | `tram` shift and γ |
| `plot()` | works | error: no `X_scale` argument | unscaled only |
| censored or truncated rows | refused | refused | yes |
| shift block, `y \| s ~ x` | refused | refused | yes |
| cluster-robust covariance | absent | absent | `vcovCL` |

These work: `vcov`, `standard_errors`, `estfun`, `sandwich_vcov`, `wald_test`, Wald
`confint`, `anova`, `aic`, `bic`, `score`, `simulate`, and `predict` (three targets
tried). On scaled fits mltpy already does more than R, which cannot predict there.

## 3. Candidates for v0.7.0

| Name | What it is | Parity or new | Value: theme / JOSS | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| Score, Cox-Snell and deviance residuals (#119) | open the existing helpers to the interaction layout | parity (score) | high / high | S: `h` and `−ψ` exist | low | R residuals at R's θ, 1e-6; also scaled | v0.7.0 |
| Pointwise `confband()` (#121) | the shift code on `InteractionTransformation.evaluate(jacobian=True)` | parity (estimate, SE) | high / high | S: Jacobian exists | low | R's `est` and `se`; scaled by finite differences | v0.7.0 |
| Simultaneous band | `simultaneous=True` with the radial-spherical `c`; shift and interaction | parity | high / high: pointwise coverage is 75 to 84 % | M: new kernel, API, tests | low | R endpoints with R's `c`; `c` at 1.5e-3; coverage simulation | v0.7.0 |
| `cumhazard` band | one more back-transformation | parity | medium / low | S | low | R | v0.7.0 |
| Joint band over several profiles | one `c` for all strata | new | high / medium | S once the band exists | low | independent-strata product rule, coverage | v0.7.0 if the API allows several rows |
| Tube-formula `c` | grid-free band | new | medium / medium | S | low: conservative | 2001-point grid, coverage | later |
| Scaling residuals | `residuals(what="scaling")` | parity | medium / medium | S | low | R on scaled fits; not on unscaled fits with a shift | v0.7.0 |
| Residuals on new data | offset and weights as arguments | parity, without R's defect | low / low | S | low | R without offset and weights | later |
| PIT / QQ data | `F(h)` per row, a plot helper | parity | medium / high | S for exact rows | low | R `predict` | v0.7.0, exact rows |
| `plot()` for scaled interactions | an `X_scale` argument | new, R fails | medium / medium | S | low | mltpy `predict` | v0.7.0 |
| Shift block `y \| s ~ x` and censored rows | the standard stratified `tram` | parity | high / high | L: layout, constraints, API (reports 02 and 08) | medium | R log-likelihood, score, Hessian | v0.7.0 |
| Profile `confint` on interactions | pins in the interaction refits | parity for γ and β | high / medium | M (report 08) | medium | `profile.tram` | v0.7.0 |
| Cluster-robust `vcov` | `vcovCL` | parity | medium / medium | S: scores exist | low | `sandwich::vcovCL` | later |

## 4. Open questions for the maintainer

1. Should `confband()` stay pointwise by default, with simultaneous as an option? I recommend that: no change for existing users, with the coverage figures in the docs.
2. R's `lwr` and `upr` are swapped for `survivor`. mltpy orders them; is that recorded as an intentional difference?
3. May ADR 0003, #121 and the `anova()` docstring be corrected as described in 2.1 and 2.4?
4. Should the `level`, scaled-`confband`, `newdata` and `scale_shift` defects be reported to the R authors?

**Not checked:** `anova` in other R packages; bands and residuals with a Laplace base;
R's floor on small probabilities in censored scores (report 08, probe 08-05), which
may limit residual parity in the far tail.

## Sources

- Sun, J. & Loader, C. R. (1994). Simultaneous Confidence Bands for Linear Regression and Smoothing. *Annals of Statistics* 22(3), 1328-1345. [doi:10.1214/aos/1176325631](https://doi.org/10.1214/aos/1176325631). Opened: pp. 1328-1330.
- R sources: mlt 1.8-4 and 1.9-0, tram 1.4-7, multcomp 1.4-32, alabama 2025.1.0, basefun 1.2-6.
