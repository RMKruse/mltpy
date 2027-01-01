# 10: Independent check of the code claims

Checker: `verify-code`. mltpy at `9d19150`; R 4.6.1 with mlt 1.8.4 / tram 1.4.7 and, for R1 to R8 and the default fits of R9,
mlt 1.9-0 / tram 1.4-8. My own scripts are `probes/10-*`, with their output next to them (`*.19.out` = mlt 1.9-0).
I compared with the authors' probes only after I had my own answer.

## Verdicts

| Claim | Verdict |
|---|---|
| R1 `confband()` ignores `level` | CONFIRMED |
| R2 `confband()` on scaled fits | CONFIRMED WITH CHANGES: scaled `tram` fits are silently wrong too (9 of 11); only 2 stop |
| R3 one-sided tests reversed | CONFIRMED |
| R4 logistic `PI`, `conf.level` | CONFIRMED |
| R5 penalty in `vcov()` of scaled `tram` | CONFIRMED WITH CHANGES: the result equals the active-set covariance to 3 digits |
| R6 NaN Hessian, floored interval score | CONFIRMED |
| R7 corner rule with `~ u + I(u^2)` | CONFIRMED |
| R8 `.Laplace$p` returns `NULL` | CONFIRMED |
| R9 R's default reports convergence when short | CONFIRMED WITH CHANGES: true, small on moderate designs, cause is the inner `reltol`; fair wording below |
| M1 existence LP | CONFIRMED WITH CHANGES: exact only without truncation, scaling, Cauchy and zero weights |
| M1 `solver="SLSQP"` accepted | CONFIRMED |
| M2 exponential one-hot SEs | CONFIRMED WITH CHANGES: size is `1000/√(order + 1)`, 378 at the default order |
| M3 censored interactions at R's θ | CONFIRMED |
| M4 `Aareg`, one covariate, exact data | CONFIRMED |
| M5 LR test conservative at order 6 | CONFIRMED WITH CHANGES: 0.5 to 1.3 %, depending on the design |
| M6 critical value without `mvtnorm` | CONFIRMED |
| M7 PI between two profiles | CONFIRMED |
| M8 reports 03 and 08 on the Rao test | No contradiction (order 3 against order 6); not usable at order 6 as it stands |

## Corrections the reports need

1. **Report 01, ADR 0003 line 403, #121:** scaled `tram` fits do not stop in general. After `as.mlt()` they return a silently wrong band.
2. **Report 08, D1:** state the limits: no truncation, no scaling, log-concave base (not Cauchy), zero-weight rows dropped, gain threshold relative to the scale of y. Near-ties
   (an MLE exists, `verified` up to 8 nats short) are a separate problem that the LP does not solve.
3. **Report 08, D3:** replace "450 to 1000" by `1000/√(order + 1)`. Merging duplicates fixes one-hot only; a Bernstein x-basis and the shift path with a covariate are still ridged.
4. **Report 08, (k):** add "response order 3". At order 6 dropping fits with a binding row leaves 3 to 6 % of fits and still rejects 8 to 11 %.
5. **Report 03, 2.7 and README line 96:** "1.3 %" is one design; write "about 1 %". A Rao test projected onto the null space of the binding rows rejected 2.8 to 4.1 %: an idea worth an issue.
6. **Report 09, 2.4 and section 5:** the cause is now tested. The inner `reltol = 1.5e-8` is what stops the fit; the inner limit of 100 iterations contributes. Add that `method = "nlminb"` inside
   `mltoptim(auglag = )` mostly repairs it, and give practical sizes next to "1 of 123 pass the gate".
7. **Any text on R5:** the covariance is usable. The defects are the asymmetric Hessian and the inconsistency with unscaled fits.

## R defects

Each was run on both mlt versions. The outputs differ in the version line only, unless stated.

### R1. `confband()` ignores `level`: CONFIRMED

Half-width / SE is 2.7217 at level 0.50, 0.80, 0.95 and 0.99, while `confint.glht()` gives 1.61, 2.14, 2.72 and 3.25
(`10-r12-confband.R`). `confband.R:25-26` never passes `level`. A workaround exists: `calpha=` passes through `...`.

### R2. `confband()` on scaled fits: CONFIRMED WITH CHANGES

- Scaled `mlt()` fits: silently wrong in all four classes (with or without shift, with or without interaction). Off by 2.0
  to 3.4 on the h scale at z = 1; h lies outside the band at 9 to 15 of 20 points.
- "Wrong" is measured against h from R's own likelihood code (`mlt(..., dofit = FALSE)$trafo`). R's `predict(type = "trafo")`
  agrees with that h to 4e-16 wherever it runs. The estimate is the plain linear form `Xθ`, in which γ enters as if
  it were a shift. It is right only where the scale covariate is 0.
- **Scaled `tram` fits do not stop in general.** After `as.mlt()`, 9 of 11 return the same silently wrong curve (`Lm`, `BoxCox`,
  `Colr`, `Coxph`, `Lehmann`, with and without strata). The two that stop do so because of R5: an active
  monotonicity row puts the solver's penalty into the Hessian, and the covariance then fails the checks of multcomp or mvtnorm.
- Without `as.mlt()`, `confband()` fails on **every** `tram` fit, scaled or not (`ncol(linfct)` error).

So report 01 ("Scaled `tram` fits: error"), ADR 0003 (line 403) and #121 ("R `confband()` refuses `stram` models") are wrong in general.

### R3. One-sided tests: CONFIRMED

`10-r3-one-sided.R`: seven classes (`negative` TRUE and FALSE), both signs of the effect, against the Wald test and the signed
likelihood-ratio root. The help pages say only "the alternative hypothesis"; the functions' own intervals settle the meaning:
"greater" returns `(L, Inf)`, so it means "coefficient above the null value".

- `score_test`: "less" is always ≤ 0.5 and "greater" always ≥ 0.5. Right only when the estimate lies below the null value.
  `score_test.coxph` and `score_test.glm` do the same.
- `perm_test` (score statistic) and `robust_score_test`: reversed in all 14 cases. `negative` plays no role, because `estfun` and
  `residuals` carry the sign of the negative log-likelihood throughout.
- The functions contradict themselves: β̂ = 0.67, "greater": p = 0.99 with the interval (0.19, Inf), which excludes 0.

`ranger` is not installed, so `robust_score_test` was run in its `lm()` form only. The sign does not depend on that choice.

### R4. `PI()`: CONFIRMED, details added

`10-r4-pi.R`, against quadrature. PI(1e-8) = −0.608, PI(−1e-8) = +0.608, PI(1e-12) = 8.9e7. The error exceeds 1e-6 below
|b| of about 1e-5. NaN starts at b = 355, where `(e^b − 1)²` overflows; b = −400 is fine. A fitted model reaches it: two rows
that differ by 1e-8 in the linear predictor give −0.608.

`conf.level`: PI, OVL and ROC limits are identical for 0.5, 0.8, 0.95 and 0.99. The help page says that `conf.level` "triggers
computation", so this is documented in a way. `level = 0.5` through `...` does work.

### R5. `vcov()` of scaled `tram` fits: CONFIRMED WITH CHANGES

`10-r5-scaled-vcov.R`, against the Jacobian of R's own gradient. With an active monotonicity row,
`Hessian()` is the true Hessian plus `Σ σ_i a_i a_iᵀ` over the active rows (σ from 3e4 to 7e9; share explained 0.99 to 1.00),
and is asymmetric by up to 39 %. Without an active row it is exact.

**But the resulting standard errors are not arbitrary.** The large penalty pins the active rows, so `vcov()` equals the
active-set (null-space) covariance to three digits in every case. The real defect is an inconsistency: R's unscaled fits
use the plain inverse Hessian, scaled fits the constrained one. Baseline SEs differ by factors of 0.01 to 0.99;
shift and scale SEs by up to 1.5 %.

### R6. Far-tail censored rows: CONFIRMED

`10-r6-r8-tails.R`, three links.

- Hessian NaN as soon as `1 − F(h)` rounds to 0: h ≥ 8.3 (normal), h ≥ 3.7 (Cox), h ≥ 37 (logistic). A `Coxph` fit of order 1 with
  one late censored patient reaches it, and `vcov()` then returns NaN without an error.
- The score is wrong much earlier. `loglik.R:113` replaces `F_r − F_l` by 6.06e-6 when it is smaller, so at h = 5 (normal) R returns
  −0.25 instead of −5.19. The floor serves right, left and interval censoring and the truncation terms. `logLik` is right, so R's gradient is not
  the gradient of R's likelihood there.

### R7. Corner rule for `interacting = ~ u + I(u^2)`: CONFIRMED

`10-r7-corner-rule.R`, n = 300, two clusters of y that are far apart at mid u. Convergence 0, no warning, constraint slack −9e-9 (so the
constraints hold to solver tolerance). Yet h′ < 0 on 7 to 11 % of the grid (min −25), h drops by 0.66 and **the fitted CDF falls by 0.17
to 0.20**. Tolerances of 1e-10 change nothing. The same data with `sumconstr = FALSE` or with `~ u` give a monotone h.

### R8. `.Laplace$p(lower.tail = FALSE, log.p = TRUE)`: CONFIRMED

Returns `NULL` in both versions: `distr.R:133` repeats the condition `!lower.tail && !log.p`. Right-censored Laplace fits stop with
"replacement has length zero". **Left-truncated Laplace fits stop too**; left- and interval-censored ones work.

## mltpy

### M1. `verified` where no MLE exists, and the proposed LP

**The criterion is right.** For a log-concave base, no truncation and no scaling, the negative log-likelihood is a sum of closed
convex functions of linear forms. Each has a recession function ≥ 0 that vanishes exactly on the cone named in report 08. So the
supremum is attained if and only if no direction in the monotonicity cone keeps all terms from falling and raises one.
`10-m1-existence.py` tests my own LP on 1500 random small samples (all censorings mixed, ties, shifts, strata, orders 1 to 3, three links):
every "no MLE" is certified by walking along the direction, every "exists" by an interior maximiser. 1500 of 1500 agree.
Report 08's function gives the same answers as mine on 800 samples.

**Where it is exact, and where not** (`10-m1-existence-attacks.py`, `10-m1-existence-compare.py`):

| Case | LP | Truth | `verified` today |
|---|---|---|---|
| Separation, ties, interval rows, offsets, order 1 | exact | – | yes, silently, when no MLE exists |
| Zero-weight rows | exact only if they are dropped first | report 08's function takes no weights | yes, where the positive-weight rows alone have no MLE |
| Ties up to 1e-9, `y = x` up to 1e-8 | "no MLE", by solver tolerance | exists, at \|θ\| ≈ 1e7 and more | yes |
| Ties at 1e-7 | "exists" | exists | yes on both solvers, but trust-constr is **8 nats short** |
| y in units with a range of about 1e8 | report 08's absolute 1e-7 gain threshold says "exists" | no MLE | – |
| Cauchy | "exists" | unbounded (six ties of eight values, order 1) | **yes, three solvers, \|θ\| up to 5e15** |
| Left truncation | "exists" | none (truncated normal with s² > ȳ²) | **yes, auglag and trust-constr** |
| Scaled fits | "exists" | unbounded as γ → ∞ (one row with scale dummy 1) | no, `rejected` |

- Report 08's sentence that the answer "holds for every γ" is true for each fixed γ and does not give joint existence.
- The LP does not repair near-ties. There an MLE exists and `verified` is still several nats short.
- The rank check in report 08 is the right one for "not unique"; my cone version only says whether the MLE set is bounded.

**`OptimizerConfig(solver="SLSQP")`** is accepted (`10-m1-solver-name.py`). Nothing validates the name. It goes to SciPy, which ignores case, but
mltpy's own branches compare with `"slsqp"`: the fit gets trust-constr's option names, so `tol` is dropped and SciPy's default applies. The only
sign is SciPy's `OptimizeWarning: Unknown solver options: gtol, xtol`. The fits were right, also above 1000 rows. `solver=None` and `"COBYLA"`
run too; `"AUGLAG"` raises SciPy's "Unknown solver AUGLAG".

### M2. Exponential one-hot interactions: CONFIRMED WITH CHANGES

`10-m2-exponential-se.py`, four designs. HEAD's SEs are all ridge-made. Their size is `1000/√(order + 1)`: 500 at order 3, 447 at order 4,
408 at order 5, so 378 at the default order 6. "450 to 1000" describes only the orders tried. Merging identical rows gives the active-set form, which equals the per-level fits and my
own null-space covariance to all printed digits. It does not help a Bernstein x-basis.
The root cause is that `log f(h) = −h` has no curvature in the intercept direction, so the Hessian is singular whatever the rows; the duplicates only block the remedy.

### M3. Censored interaction, and interaction plus shift: CONFIRMED

`10-m3-strat-cox.{R,py}`: `survival::veteran`, 4 strata, 58 of 137 rows censored, 61 beyond the support. My numpy evaluation equals
R's `logLik` at R's coefficients to 6e-16 (strata only), 1e-16 (strata plus two shifts) and 9e-16 (contrast coding), and at a second point to 1e-15.

### M4. `Aareg` with one covariate and exact data: CONFIRMED

`10-m4-aareg.{R,py}`, two simulated additive-hazard models (n = 400, order 4): `t | x ~ 1` with numeric x through
`BernsteinBasis(1)`, and `s | 0 + g ~ 1` through `OneHotBasis(2)`. All three solvers are `verified`. mltpy's log-likelihood is 7.6e-7 and
1.1e-7 nats above R's. At R's own coefficients mltpy returns R's `logLik` to all nine printed decimals. The cumulative hazards differ by at most
7e-3 where H is 13. Two limits to state with the claim: R pins `Bs1 = 0`, so `n_free_params_` is 10 against R's 8 and AIC differs; and the
support must start at 0, otherwise it is another model.

### M5. LR test of "is the interaction needed?": CONFIRMED WITH CHANGES

`10-m5-m8-size.py`, logistic base, h(y|x) = h₀(y) + x exactly, nominal 5 %. M8 uses the same table. ± is one Monte Carlo standard error.

| x-basis, n | Order | Replicates | Shift fits with a binding row | LR | Rao | Rao, projected |
|---|---|---|---|---|---|---|
| bs(1), 300 | 1 | 3000 | 0 % | 5.7 ± 0.4 | 5.8 ± 0.4 | 5.8 |
| bs(1), 300 | 2 | 3000 | 0 % | 3.2 ± 0.3 | 3.7 ± 0.3 | 3.7 |
| bs(1), 300 | 3 | 3000 | 3 % | 3.0 ± 0.3 | 4.0 ± 0.4 | 3.9 |
| bs(1), 300 | 6 | 3000 | 94 % | **0.6 ± 0.1** | **19.0 ± 0.7** | 4.1 ± 0.4 |
| bs(1), 300, curved h₀ | 6 | 3000 | 97 % | 0.5 ± 0.1 | 9.8 ± 0.5 | 2.8 ± 0.3 |
| bs(1), 2000 | 6 | 1500 | 76 % | 0.9 ± 0.3 | 8.2 ± 0.7 | 4.1 ± 0.5 |
| bs(1), 2000, curved h₀ | 6 | 1500 | 99.9 % | 0.6 ± 0.2 | 28.0 ± 1.2 | 2.9 ± 0.4 |
| one-hot, 2 groups, 200 | 1 | 3000 | 0 % | 4.6 ± 0.4 | 4.6 ± 0.4 | 4.6 |
| one-hot, 2 groups, 200 | 3 | 3000 | 6 % | 3.3 ± 0.3 | 3.8 ± 0.4 | 3.9 |
| one-hot, 2 groups, 200 | 6 | 4000 | 96 % | **1.0 ± 0.2** | **20.0 ± 0.6** | 3.7 ± 0.3 |

The direction holds in every design: about right at order 1, strongly conservative at the default order 6. It does not go away at n = 2000.
Say "0.5 to 1.3 % in the designs tried", not "1.3 %" (my copy of report 03's kind of design gives 1.0 ± 0.2). The order 2 and 3 tests are mildly conservative too
(3 to 4 %), also where the shift fit has no binding row. I did not look for the cause.

### M6. Critical value of the simultaneous band: CONFIRMED

`10-m6-calpha.{py,R}`, my own radial-spherical code against `mvtnorm` 1.4-2 `pmvnorm` with 2e6 points and a root search, 95 %, K = 20:

| Correlation | numpy/scipy, 2^16 points | mvtnorm, tight, three seeds | default `qmvt`, sd over six calls |
|---|---|---|---|
| exact rank 4 | 2.51167 (sd 4e-5) | 2.5109, 2.5112, 2.5122 | 6e-3 |
| nearly singular: order 6 on 20 points in [0.3, 0.5], eigenvalues 19 to 2e-9 | 2.21592 (sd 3e-5) | 2.2155, 2.2161, 2.2159 | 4e-3 |
| rank 2, neighbours correlated 0.99997 | 1.97535 (sd 6e-6) | 1.97535 three times | 4e-5 |

- The rank 2 case has an exact answer by one-dimensional quadrature, 1.9753454. Both agree with it.
- The remaining differences are `mvtnorm`'s own error. 1e7 plain Monte Carlo draws agree within one standard error (6e-4).
- **One detail to specify:** the eigenvalue cut. With a cut of 1e-12 the nearly singular case keeps all 20 directions, twelve of them of size 1e-9, and the sd grows 30-fold
  (1e-3). A cut of 1e-6 relative changes the answer by less than 1e-4.

### M7. PI between two profiles: CONFIRMED

`10-m7-pi.{R,py}`: a stratified logistic model and a normal model linear in x, order 5. My quadrature at R's coefficients equals R's integral of
`predict()` to 7e-14 (0.614914837708 and 0.591760698288). End to end the difference is 1e-4 and 1e-5, from R's fit.

mltpy's `predict()` raises outside the support, while R extends h linearly. An integral over the support alone misses the mass of Y_n above it: 0.0023 in
the first model. Adding `(1 − F_n(b))·F_r(b)` closes the gap, and the rest is bounded by the two tail masses (below 2e-6 here) whatever the tails are. So
the library does not need the extrapolation for a PI.

### M8. Reports 03 and 08 on the Rao test: no contradiction, and NOT usable at the default order as it stands

- **Why they differ.** Report 08 used response order **3** with n = 400 and dropped the few fits with a binding row (1 and 7 of 400). Report 03 used orders 1 to 6 and kept
  all fits. At order 3 both say 4 to 5 %, and so do I (table in M5). Report 08's text does not give the order, which makes its rate look general.
- **At order 6 the plain Rao test rejects 8 to 28 %** in my designs, and it got worse with n in one of them. Report 03's 20.6 % is right.
- **Report 08's remedy, leaving out fits with a binding row, does not rescue it.** At order 6 and n = 200 or 300 only 3 to 6 % of the shift fits have none, and among those the test still
  rejects 11 ± 2, 8 ± 3 and 9 ± 2 %.
- **A simple repair looks promising:** project the score and the information onto the null space of the shift fit's binding rows, and take χ² with `order − binding rows`
  degrees of freedom. It rejected 2.8 to 4.1 % in every order 6 design above. I did not measure its power or prove the law, so this is a candidate for an issue, not a result.

### R9. R's default fit "reports convergence 0 always": CONFIRMED, wording must change

`10-r9-{data,fit,referee}.R`, `10-r9-compare.py`. Nine designs of my own: orders 4x2, 6x3 and 6x4, one-hot with 2 and 4 levels, n = 272 to 1000, four on
real data (`faithful`, `quakes`, `ChickWeight` twice). Referee: R's `logLik` at mltpy's coefficients, which equals mltpy's to all six printed decimals.
First-order check: my own non-negative least squares residual from **R's** score and the constraint matrix, not mltpy's gate.

**(a), (b), (c): R's default** (convergence 0 in 9 of 9; mlt 1.8.4 and 1.9-0 give the same gaps):

| Design | Gap, nats | My KKT residual | Largest coefficient shift, SE | Largest CDF shift | `activeset_nlminb`, nats |
|---|---|---|---|---|---|
| 4x2, normal, n 500 | 2.5e-5 | 1e-5 | 0.003 | 0.0001 | 0 |
| one-hot 2, order 4, logistic, n 800 | 1.2e-3 | 1e-5 | 0.04 | 0.0001 | 0 |
| 6x3, location-scale, n 300 | 0.010 | 5e-5 | 0.006 | 0.0017 | 2e-9 |
| 6x4, skewed, logistic, n 1000 | 0.064 | 3e-5 | 0.04 | 0.0034 | 5e-8 |
| 6x3, Weibull, n 600 | 0.075 | 5e-5 | 0.04 | 0.0044 | **fails, code 1** |
| `faithful` 6x3 | 7e-5 | 6e-5 | 0.002 | 0.0003 | 4e-8 |
| `quakes` 6x3 | 9e-6 | 9e-6 | 0.002 | 0.0000 | 7e-7 |
| `ChickWeight`, diet, one-hot 4 | 4e-4 | 9e-5 | 0.004 | 0.0003 | 8e-8 |
| `ChickWeight`, time 6x3 | 0.17 | 5e-5 | 0.04 | 0.0024 | 6e-9 |

- The KKT residual is per unit weight, with rows of slack below 1e-4 counted as active. R's points are near-stationary (1e-5 to 1e-4) and miss a 1e-6 gate by a factor of 10 to 100.
  With R's own residual slack not forgiven (1e-7) it is 1e-5 to 2e-3.
- **Does it matter in practice? Hardly, on designs of this size.** Medians move by at most 0.006 and 90 % quantiles by at most 0.025 standard deviations of y; a 95 % interval for h at the centre
  moves by at most 1.5 % of its length. In two designs h moves by 0.3 and 0.9 SE in places. The second is an extrapolation with no data near it (weight 323 g at day 2, h = 19.7).
- It does matter for log-likelihood differences (0.17 nats is 0.33 in an LR statistic) and for parity tests at rtol 1e-6, which cannot pass.
- Report 09's larger losses (52 of 123 above 0.1, 17 above 1) come from harder designs: order 8 to 10, sparse strata, n = 60. Mine has 1 of 9 above 0.1 and none above 0.2.

**(d) Can R's default be made to converge? Yes.** Report 09's reading of the source is right, and its open point is now measured:

| Setting (mlt 1.8.4) | Designs > 1e-3 nats short | Largest gap | Reports failure |
|---|---|---|---|
| default | 5 of 9 | 0.17 | 0 |
| `mltoptim(auglag = list(..., maxit = 20000))` | 5, **identical coefficients** | 0.17 | 0 |
| `mltoptim(abstol = 1e-12, reltol = 1e-14)` | 5 | 0.17 | 0 |
| inner `maxit` 500 or 20000, passed to `control.optim` directly | 3 | 0.03 | 0 |
| inner `reltol = 1e-14`, same route, with or without `maxit` | **0** | 7e-7 | 0 |
| `mltoptim(auglag = list(..., method = "nlminb"))["auglag"]` | 1 | 0.07 | 2, one of them the 0.07 |
| `mltoptim()["spg"]` | 2 | 0.09 | 1, the 0.09 |
| refit from the default's own coefficients (`theta = coef(m)`) | 3 | 0.08 | 0 |

- Report 09's "tightening `abstol` and `reltol` to 1e-12 did not help" is right for the settings `mltoptim()` exposes, and misleading for the cause.
- So `maxit` in `mltoptim(auglag = )` has no effect, as report 09 says: it goes into alabama's `control.outer`, which never reads it. But the **main** cause is the inner
  `reltol = 1.5e-8`, not the limit of 100 iterations, which was hit in 0 to 2 inner runs per fit. Neither can be set through `mltoptim()`; I called alabama with `control.optim`
  from a user-written optimiser.
- The setting any user can reach is `method = "nlminb"`, or `activeset_nlminb` in 1.9-0.
- `activeset_nlminb` was exact in 8 of 9 and failed in 1 with an honest code 1 and a warning.

**(e) Flat directions in mltpy: CONFIRMED** (`10-r9-flat.py`, my own likelihood and gradient). `x_sc_oh6_order10` (67 coefficients, 240 rows):

| Seed | Solver | Verdict | Short by | My KKT residual | Smallest reduced Hessian eigenvalue | Largest CDF shift |
|---|---|---|---|---|---|---|
| 3 | trust-constr | `verified` | 0.217 | 5e-7 | 3e-8 | 0.003 |
| 4 | trust-constr | `verified` | 0.618 | 4e-7 | 0 to rounding | 0.011 |
| 4 | auglag (default) | `rejected` | 2.32 | 8e-5 | 0 to rounding | 0.022 |

The gate does what it says: these points are first-order stationary at 1e-6. But `verified` does not bound the gap, and this applies to R's points too: a small residual is no proof
of a small gap, on either side. For seed 4 the best point known is itself not the maximum (predicted gain 0.5), so the gaps are lower bounds.

**Wording that is fair to R:**

> On interaction models, mlt's default optimiser (`auglag`) reported convergence for every data set although its point was usually short of the maximum: by less than 0.2
> log-likelihood units on nine moderate designs (order up to 6x4, n = 272 to 1000), which changed coefficients by less than 0.05 standard errors and the fitted distribution by less than
> 0.005, and by more than 1 unit on some demanding ones (high order, sparse strata, scale terms). The cause is the tolerance of the inner optimiser, not the model or the likelihood. R users
> can avoid it: mlt 1.9-0's `activeset_nlminb` reaches the same maximum as mltpy on most of these designs and usually reports a failure where it does not. On shift models without truncation the default is fine.
> mltpy's default verified its own point on 120 of 123 data sets and said so for the other three. Its check is first order, so it does not bound the remaining gap; with non-default solvers, verified points
> up to 0.6 units short were seen on nearly flat likelihoods.

The "more than 1 unit", "120 of 123" and shift-model parts rest on report 09's table, which I did not rerun; the rest is measured here. My check agrees with the gate's: 0 of 9 default
points pass at 1e-6.

Do **not** write "R's fits are wrong", "R does not converge", or "passes mltpy's gate on 1 of 123" without the practical sizes next to it: that count measures a 1e-6 threshold R never aimed at.

## Limits

- M4 to M8 ran against mlt 1.8.4 only. The R9 settings in (d) ran on 1.8.4 only; default and `activeset_nlminb` on 1.9-0 as well.
- R7: the two last cases in `10-r7-corner-rule.R` (smooth effect, right-censored) did not give a usable fit and are not evaluated.
- R9 does not cover shift models, censoring or truncation. I did not rerun report 09's 123 data sets, and I did not use `tests/_solver_checker.py`; the residual is my own.
- M5 and M8: logistic base and one effect size only. The projected Rao test has no power study.
