# Tests and effect measures of `tram` for v0.7.0

> **Corrected by the independent check** ([report 10](10-verification-code.md)). Section 2.7: read "1.3 %" as "about 1 %"; other designs gave 0.5 to 1.0 % (M5). A Rao test projected onto the null space of the binding rows rejected 2.8 to 4.1 % at order 6 (M8). Section 2.6: PI needs no extrapolation beyond the support (M7).

R sources: tram 1.4-7 (all `file:line` without a package name refer to
`tram_1.4-7/R/`), mlt 1.8-4. `diff -rq` of tram 1.4-7 against 1.4-8 shows no
change under `R/` or `man/`, so everything here holds for both.

## 1. Summary

1. None of the eight tram functions handles an effect that is itself interacting.
   The tests need a shift or scale coefficient; the effect measures need a
   constant shift and stop on scaled models.
2. **For v0.7.0: PI (AUC) and ROC between two covariate profiles of any
   interaction or scaled model.** tram cannot do this. A prototype matches R's
   integrated `predict()` to 2.5e-14, and its intervals covered 95-96 %.
3. OVL, TV and L1 get a point estimate there, but **no delta-method interval**: it
   covered 0 % when the two groups are equal.
4. **For v0.7.0: `score_test`.** Its formula matches R to 2e-15 at R's coefficients.
5. The permutation test: document it with `scipy.stats.permutation_test`, which
   reproduces `coin`'s exact p-value. `robust_score_test` needs random forests: later.
6. R has bugs here that must not be ported (section 2.8).

## 2. Findings

### 2.1 `score_test` (`methods.R:332-458`)

**Algorithm.** For coefficient β_j and null value b: refit with β_j = b
(`methods.R:367`), put the refit's coefficients θ̃ into the full model, and take

    Z(b) = Σ_i estfun_ij(θ̃) · sqrt([H(θ̃)⁻¹]_jj)            (methods.R:374-377)

with the variance from the Schur complement (`vcov.tram`, `methods.R:107-117`)
and a N(0, 1) reference. `estfun` in mlt is the score of the *negative*
log-likelihood, so Z_R = −(∂ℓ/∂β_j)·√V (probe `03-score-test.R`, part 1:
`estfun_sum 18.1617`, `dloglik −18.1617`).

**Interval: score inversion**, approximately. Z is computed on 25 points across
the Wald interval of level 1 − α/5, interpolated by a Hyman spline, and read off
by `approx` at the normal quantiles; points outside are extrapolated by `lm`
(`methods.R:386-425`). The fallback, and `Taylor = TRUE`, is Wald.

**Accepts** any `tram` fit, one coefficient of `coef(object)` at a time, i.e.
shift and scale terms only (`methods.R:343`). There are further methods for
`glm` and `coxph`. Probe `03-score-test.R`, part 3:

| Model | Result |
|---|---|
| BoxCox, Colr, Coxph (right-censored), Lehmann, Lm, Survreg, Polr | works |
| Stratified `y \| 0 + s ~ trt`; continuous interaction `y \| x ~ trt` | works for `trt` |
| `y \| trt ~ 1`, testing `trt` | error: `all(parm %in% names(cf)) is not TRUE` |
| Scaled `y ~ trt \| trt`, and stratified + scaled | works for `trtB` and `scl_trtB`, but see 2.8 (d) |

`Aareg` refuses constant linear terms (`models.R:63-64`), so it never has a
coefficient to test.

**mltpy today** (probe `03-parity.py`, no library change). Relative difference
to R with a tight R optimiser:

| Model | Z | Interval, R's algorithm | Interval, root search |
|---|---|---|---|
| Colr | 9.6e-8 | 1.6e-5 | 1.6e-5 |
| BoxCox | 9.4e-6 | 1.2e-6 | 1.2e-6 |
| Lehmann | 9.3e-7 | 4.1e-5 | 4.2e-5 |
| Coxph, right-censored | 6.6e-6 | 1.4e-4 | 1.4e-4 |

On mltpy's side the root search and R's spline agree to 4e-6 or better, so a root
search is the simpler implementation and loses no parity.

**Reaching rtol 1e-6.** Z depends to *first* order on the nuisance parameters,
so R's optimiser error enters directly: R's default fit against its own tight
fit differs by 7e-5 in Z and 1.7e-4 in the interval (part 4). So validate in two
steps:

1. the formula at R's own constrained coefficients. mltpy's `score_matrix` and
   `hessian` give R's Z to at most 1.8e-15 on all four models (`03-gaps.py`);
2. end to end, at about 1e-4.

### 2.2 `score_test` on stratified models without a shift block

mltpy's interaction layout is `[vec_C(Θ) | γ]` with no β, and it rejects
`fixed_params` (`src/mltpy/optimizer.py:2919-2942`). Neither is an obstacle: the
constrained refit at β = b *is* an interaction fit with `offset = b·x`, which
mltpy supports. Probe `03-interaction.py`, part A, against
`Colr(y | 0 + s ~ trt)`:

| Quantity | mltpy | R | rel. |
|---|---|---|---|
| β̂, as the root of the score | −1.3103062 | −1.3104116 | 8.0e-5 |
| SE | 0.2398805 | 0.2398822 | 6.9e-6 |
| Z at 0 | 5.5771973 | 5.5772414 | 7.9e-6 |
| 95 % interval | −1.7726927, −0.8456830 | −1.7730171, −0.8457190 | 1.8e-4, 4.3e-5 |
| Blocked permutation Z | 5.3017949 | 5.3017940 | 1.6e-7 |

At b = 0 this needs only the interaction fit already in hand: a test of an
omitted covariate, i.e. a diagnostic for the interaction model. Missing in
mltpy: the cross information between x and Θ, −∂²ℓ/∂h² per row times the design.

### 2.3 `perm_test` (`methods.R:492-832`)

**Algorithm (Score).** Refit with β_j = 0, take the residuals r_i scaled by √V,
and hand them to `coin::independence_test(r ~ x)`, or `r ~ x | block` when the
model has an interacting term (`methods.R:519-524`, `585-595`). Null value 0
only (`methods.R:527`). The asymptotic version is

    T = Σ r_i x_i,  E = r̄ Σ x_i,
    Var = mean((r − r̄)²) · (n Σ x_i² − (Σ x_i)²)/(n − 1),  Z = (T − E)/√Var,

summed over blocks. Reproduced by hand to all printed digits, blocked and
unblocked (`03-perm-robust.R`, parts 2 and 4), and from mltpy to 4.8e-8 … 1.7e-6
in Z (`03-parity.py`). √V cancels, so this holds on scaled models too (1.3e-7).

**Interval:** the permutation quantiles, mapped through the same spline of Z(b)
(`methods.R:597-680`).
**Accepts** shift and scale coefficients. The Likelihood and Wald variants refuse
scale terms (`methods.R:707`) and refit 1000 times; R's help page calls them
"highly expermimental". A continuous interacting term fails ("'block' is not a
factor"), as do non-integer weights.

**Is the asymptotic version enough?** For a first release, yes: at n = 16 the
exact p is 0.0371 against 0.0414 asymptotic. Exact and Monte Carlo:

- *Exact*: `coin` offers it for two samples only (error on a continuous x). Full
  enumeration of all 12 870 splits gives `coin`'s 0.037140637 exactly, so small
  samples can be matched without porting `coin`'s algorithms. Larger samples
  would need its split-up or shift algorithm.
- *Monte Carlo*: cannot match digit for digit, since the draws come from R's
  generator (0.0382 with 1e4 draws). Only a binomial tolerance is testable.
- `scipy.stats.permutation_test` on the residuals covers both, and scipy is
  already a dependency. Its exact p equals `coin`'s: 0.091686091686 on another
  sample of 16 (`03-gaps.py`).

### 2.4 `robust_score_test` (`robust-score-test.R:5-181`)

**Algorithm.** Refit at the null value; residualise the design column of `parm`
on all other columns with a random forest (`:115-144`), and with
L_i = r_i · (x_i − x̂_i) take Z = √n · mean(L)/sd(L) (`:39-55`). Interval: root
search on Z(b) (`:147-181`), off by default. Accepts shift and scale terms.
With `ranger` absent it falls back to `lm()`, which I reproduced by hand
(`03-perm-robust.R`, part 5; Z = −4.6537792 both ways); it ran on stratified and
scaled models. **The default `ranger` path is unverified: `ranger` is not
installed here.** Forest results cannot be reproduced in numpy/scipy, so a port
would have to take the residualised column, or a callable, from the user.

### 2.5 PI, OVL, TV, L1, ROC (`methods.R:1469-1762`)

Let b = h(y|reference) − h(y|newdata), constant in y. R's PI is then
P(Y_reference ≤ Y_newdata), the AUC with `newdata` as the diseased group:

| Measure | Normal | Logistic | Min. / max. extreme value |
|---|---|---|---|
| PI (`:1684-1699`) | Φ(b/√2) | e^b(e^b − 1 − b)/(e^b − 1)² | expit(b) |
| OVL (`:1719-1742`) | 2Φ(−a/2), a = \|b\| | 2·expit(−a/2) | 1 + e^{a/(e^{−a}−1)} − e^{−a/(e^a−1)} |

TV = 1 − OVL (`:1545`), L1 = 2(1 − OVL) (`:1566`), and
ROC(p) = 1 − F(F⁻¹(1 − p) − b) (`:1586-1587`). PI and OVL agree with numerical
integration to all printed digits for all four links
(`03-effect-measures.R`, part 1).

**Interval:** Wald for β from `multcomp::glht`, then transformed
(`:1628-1659`). It is *simultaneous* over all rows by default, so it depends on
the seed (about 5e-5 between two seeds). For parity use one contrast, or
`calpha = univariate_calpha()`.

**Accepts** four links only; exponential and Cauchy stop.

| Model | Result |
|---|---|
| Stratified, same stratum | works |
| Stratified, profiles from *different* strata | returns the within-stratum value, no warning |
| `y \| trt ~ 1` | error |
| `y \| trt ~ x`, profiles differing in `trt` | returns an empty result, no error |
| Scaled (`stram`) | error: "no PI method defined for objects of class stram" (`:1481`, also OVL, TV, L1, ROC) |

R's own comment says "response-varying coefficients are not allowed -> add
check" (`:1625-1626`).

**mltpy today:** `theta_` and `vcov()` give PI and OVL with intervals to
6e-8 … 2.6e-6 of R (`03-parity.py`), limited by R's fit.

### 2.6 The extension that fits the theme

For any two profiles r (reference) and n (newdata) of any fitted model,

    PI = P(Y_r ≤ Y_n) = ∫ F(h_r) f(h_n) h_n' dy
    ∂PI/∂θ = ∫ f(h_r) f(h_n) [h_n' ∂h_r/∂θ − h_r' ∂h_n/∂θ] dy
    ROC(p) = 1 − F_n(F_r⁻¹(1 − p))

OVL follows from the points where the two densities cross. ROC already works through
two public `predict()` calls. Everything needed
(`h`, `h'`, `∂h/∂θ`) is returned by `InteractionTransformation.evaluate`.
Probe `03-interaction.py`:

| Check | Result |
|---|---|
| PI and OVL of `y \| 0 + trt ~ 1` at R's coefficients, against R `predict()` integrated | 2.5e-14, 2.2e-16 |
| Same, end to end | 1.4e-4, 5.3e-5 (R's log-likelihood is 1e-3 lower than mltpy's) |
| ROC at p = 0.1 … 0.9, end to end (`03-roc.py`); same for a constant shift against `tram::ROC` | 1.7e-4; 1.8e-6 (absolute) |
| Scaled BoxCox against the binormal form Φ(β/√(1 + s²)), s = e^{γ/2} | 2.7e-14 |
| Delta-method SE, analytical against finite differences | 0.034012, 0.034017 |

The small SE difference is the probability mass outside the support, which the
prototype's gradient leaves out. **Design decision:** the density continues
beyond `support`; the prototype extends h linearly, as R does, while mltpy's
bases raise there.

Coverage of 95 % delta-method intervals on the logit scale, order 6, 1000
replicates each (`03-calibration.py`):

| Design | True PI | PI coverage | True OVL | mean OVL estimate | OVL coverage |
|---|---|---|---|---|---|
| logistic, location and scale differ, n = 200 | 0.400 | 0.963 | 0.752 | 0.740 | 0.940 |
| normal, small shift, n = 100 | 0.416 | 0.964 | 0.881 | 0.828 | **0.889** |
| min. extreme value, strong effect, n = 200 | 0.049 | 0.951 | 0.233 | 0.232 | 0.967 |
| normal, no difference, n = 200 | 0.500 | 0.954 | 1 | 0.904 | **0.000** |

PI is reliable throughout. OVL is not: 1 is the edge of its range, a flexible
model always finds some difference, and the delta method cannot reach the edge.
Sewak and Hothorn report the same failure for other OVL-based methods at J = 0
(arXiv:2208.03679, section 3). For a constant shift the problem does not arise,
because the interval for β is transformed.

### 2.7 Is the interaction needed? A caution about `anova()`

A natural companion is a test of a constant against a response-varying effect.
Rejection rates at a nominal 5 % under proportional odds, n = 200, 2000
replicates (`03-calibration.py size`):

| Order | Shift fits with a binding monotonicity row | LR, `anova()` | Rao test |
|---|---|---|---|
| 1 | 0 % | 5.1 % | 5.1 % |
| 2 | 0 % | 3.7 % | 3.6 % |
| 3 | 5.5 % | 3.6 % | 4.4 % |
| 6 (the default) | 96 % | **1.3 %** | **20.6 %** |

The χ² reference assumes that no constraint binds, and at the default order one
almost always does. Do not ship the Rao test, and document that `anova()` is
conservative here. The Rao and LR statistics themselves match R (1.5e-4, 2.2e-4).

### 2.8 R behaviour that must not be copied

| | Problem | Evidence |
|---|---|---|
| a | One-sided `score_test` p-values use `abs(stat)` (`methods.R:383-384`), so "less" is always ≤ 0.5 and "greater" always ≥ 0.5 | β̂ = 1.23: "greater" p = 0.99999, Wald 8.0e-6; "less" p = 7.2e-6 while its interval (−∞, 1.696) contains 0 |
| b | `perm_test` and `robust_score_test` follow the sign of `estfun`, so "greater" tests for a *smaller* coefficient | "greater", β̂ = 1.23: p = 0.99996 and 1; β̂ = −1.86: 9.9e-5 and 1.0e-5 (Wald 0.9999) |
| c | Logistic `PI` loses all accuracy near 0 and overflows | PI(1e-7) = 0.494, PI(1e-8) = −0.608, PI(1e-12) = 8.9e7, PI(400) = NaN |
| d | On scaled models `Hessian()` ignores its parameter argument and evaluates at the MLE (mlt 1.8-4 `mlt.R:569`, unchanged in 1.9-0 `mlt.R:602`), so Z(b) uses the wrong variance | Z = 5.855 against 5.994 at θ̃; using V at the MLE, mltpy matches R to 6.7e-5. Intervals differ by up to 5 % |
| e | `conf.level` only switches intervals on; the level stays 95 % | conf.level 0.5, 0.9, 0.999 give identical limits |
| f | `TV` and `L1` return lwr > upr | TV 0.347, "lwr" 0.455, "upr" 0.230 |
| g | `reference = newdata` loses the sign without `conf.level` | 0.7257 against 0.2743 with it |
| h | `perm_test`: `alpha - 1e3` (`:605`) is presumably meant as `1e-3`, so the lower quantile can be stepped down by 1e-4 on rounding error alone | asymptotic interval: `pperm(qperm(.025)) − .025` = 2.8e-17, achieved level 0.9501 |

R's help page also states PI the wrong way round, as P(Y₁ ≤ Y₀) for `newdata` = x₁
(`tram-methods.Rd`, Details). The code returns 0.701 where the data have
P(Y_reference ≤ Y_newdata) = 0.694 (`03-roc.R`); the page's examples agree with the code.

For a negative coefficient (a) happens to give the right answer (Colr, β̂ = −1.15:
"less" p = 2.9e-6). mltpy should test in the direction of `beta_` and list these
as deliberate differences.

### 2.9 Papers

Read in the sections that matter here:

- **Score test and PI intervals:** Sewak, Hothorn, *Estimating transformations for
  evaluating diagnostic tests with covariate adjustment*, Stat. Methods Med. Res.
  32(7), 2023, doi:10.1177/09622802231176030; read as the 2022 preprint
  *Transformation models for ROC analysis*, arXiv:2208.03679v2. Section 2.4 gives the
  Rao statistic with the Schur complement, its inversion, the delta method and
  a simulation interval. Its AUC uses the difference of two shift terms, so
  response-varying effects are not covered.
- **PI of scaled models:** Siegfried, Kook, Hothorn, *Distribution-Free
  Location-Scale Regression*, Am. Stat. 77(4), 2023,
  doi:10.1080/00031305.2023.2203177, arXiv:2208.05302v4. Gives the closed form for
  the normal link, of the type I checked against, which tram 1.4-8 does not
  implement. Section 3.1.2 also has a bivariate permutation test of γ = β = 0 for
  crossing hazards, from shift and scale score residuals.
- **`robust_score_test`:** Kook, Saengkyongam, Lundborg, Hothorn, Peters,
  *Model-Based Causal Feature Selection for General Response Types*, JASA 120(550),
  doi:10.1080/01621459.2024.2395588, arXiv:2309.12833v4. Algorithm 2 and Theorem 15;
  R's code is its one-dimensional case, with n − 1 in the variance. The regression method is left open.
- **Permutation moments:** Hothorn, Hornik, van de Wiel, Zeileis, *A Lego System for
  Conditional Inference*, Am. Stat. 60(3), 2006, doi:10.1198/000313006X118430; read as
  the preprint in `coin` 1.4-6. Its E and V are the formulas in 2.3; it credits them
  to Strasser and Weber (1999), which I did not open.
- Hothorn, Möst, Bühlmann, *Most Likely Transformations*, Scand. J. Stat. 45(1), 2018,
  doi:10.1111/sjos.12291, arXiv:1508.06749v4. R cites it for `score_test`, but a text
  search finds score contributions and Wald-type intervals, no score test.

Only the abstract read (Crossref): Thas, De Neve, Clement, Ottoy, *Probabilistic
Index Models*, JRSS B 74(4), 2012, doi:10.1111/j.1467-9868.2011.01020.x; De Neve, Thas,
Gerds, *Semiparametric linear transformation models: Effect measures, estimators,
and applications*, Stat. Med. 38(8), 2019, doi:10.1002/sim.8078, which proposes the
PI as the common effect measure for transformation models.

## 3. Candidates

| Name | What | R parity or new | Value: theme / JOSS | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| PI (AUC) and ROC between two profiles | shift, interaction and scaled fits; PI with a delta-method interval | shift: parity; the rest new | high / high: tram stops here | M: quadrature, gradient, tails | tails outside the support | closed forms; R `predict()` integrated; binormal form; coverage | **v0.7.0**; a band for the ROC is untested |
| OVL, TV, L1 between two profiles | as above | shift: parity; the rest new | medium / medium | S once PI exists | no valid interval near OVL = 1; estimate biased down | as above | **v0.7.0**: interval for constant shifts only |
| `score_test`, shift and scale terms | Z, p, inverted interval | parity (unscaled) | low / medium | S–M: pieces exist, refits as in profile `confint` | failed refits on the way | at R's θ̃ 1e-6 (reached: 2e-15), end to end 1e-4; scaled: own oracle, not R | **v0.7.0** |
| `score_test` on interaction fits | omitted covariate, or common effect in a stratified model, through `offset` | parity with `y \| 0 + s ~ x` | high / medium | M: cross information, API for "a covariate not in the model" | API design | as for shift terms | **v0.7.0**, after #119; simpler if the shift block comes (reports 01, 04, 08) |
| Permutation test, asymptotic | residuals and moments, blocks | parity | medium / low | S | small | `coin` 1e-6 at given residuals | document in v0.7.0, function later |
| Permutation test, exact / Monte Carlo | enumeration or draws | partly | low / low | S via scipy, L natively | not reproducible draws | enumeration | later |
| `residuals(what="scaling")` and the shift + scale permutation test | detects crossing effects (Siegfried et al.) | parity for the residuals | medium / medium | S-M | few users | mlt `residuals(what = "scaling")`, `coin` | later |
| Permutation Likelihood / Wald | 1000 refits | parity | low / low | M | "experimental" in R | none exact | never |
| `robust_score_test` | user supplies the residualised column | parity only without forests | low / medium | S–M | `ranger` not reproducible | `lm()` fallback | later |
| Rao test of a constant effect | see 2.7 | new | high / medium | M | rejects 20.6 % at nominal 5 % | simulation | not as is; note on `anova()` in v0.7.0 |

## 4. Questions for the maintainer

1. Are effect measures "inference and diagnostics", or a separate theme? They are
   the only item here where mltpy would go beyond tram.
2. Mass outside `support`: extend h linearly as R does, or integrate over the
   support and report the missing mass?
3. One-sided tests in the direction of `beta_`, deliberately unlike R?
4. If the shift block `a(y) ⊗ b(x) + z'β` enters v0.7.0, `score_test` should be built
   on it. Otherwise, is the offset route (one coefficient at a time) worth an API?
5. OVL on interaction models: a point estimate without an interval, or leave it out?
6. Should R's bugs (2.8) be reported upstream?

## 5. Probes

In `probes/`: `03-score-test.R`, `03-perm-robust.R`, `03-effect-measures.R`,
`03-reference.R` with `03-parity.py`, and `03-interaction-reference.R` with
`03-interaction.py`, `03-gaps.R` with `03-gaps.py`, `03-roc.R` with `03-roc.py`,
and `03-calibration.py`. Each names its command in the header. R 4.6.1, tram 1.4.7,
mlt 1.8.4, coin 1.4.6; mltpy at `9d19150`.
