# What v0.7.0 should contain

Scope research for the milestone "Interaction model inference and diagnostics",
2026-12-31 to 2027-01-01. mltpy at `9d19150` (v0.6.0). R 4.6.1 with mlt 1.8.4, tram
1.4.7, basefun 1.2.6, unless stated.

Nine reports (01 to 09) were written in parallel; two more (10, 11) then tried to refute their main
claims. This page uses the corrected versions. Nothing in `src/` or `tests/` was changed.
The tickets were filed on 2027-01-01, after the maintainer's approval.

## 1. Answer

**v0.7.0 should make interaction models complete: every kind of data and every shift term
R accepts, with inference that says when it cannot be trusted.** The two open tickets
(#119 residuals, #121 bands) are the smallest part of that.

1. **#119 and #121 are small.** The code they need exists; prototypes match R to
   about 1e-15 at R's θ.
2. **The real gap is the model class.** mltpy fits interactions to exact data only, and
   without a separate shift term. All 8 strata models in the tram vignette are censored or
   ordinal, and 6 also have a shift: mltpy can fit none of them jointly. The likelihood code for
   them exists on the shift path and can be reused.
3. **mltpy has a reliability hole of its own.** `verified` does not imply that a maximum
   exists. A Cox model with no event in one arm returns β ≈ −34, `converged=True`, no
   warning. This affects v0.6.0 today and gets common once strata may be censored.
4. **Simultaneous and contrast bands are the best new inference.** They need only numpy and
   scipy, and the contrast band answers the question an interaction model is fitted for.
5. **mltpy finds and certifies the maximum where R's default stops short** (2.2). On typical designs
   the practical effect is small, so the paper should claim checked results, not "R is wrong".
6. **JOSS does not depend on features alone.** Evidence that the software is used in research is a
   gate; your own use counts, even unpublished, if you can show it to the editors. Use by others is
   expected and weighed in review. Neither is on record today, so a desk rejection is likely.
   Start on this now; it takes longest.

The order of work is in section 4, the ticket drafts in [tickets.md](tickets.md), the
decisions only you can take in section 6.

## 2. What we found

### 2.1 Against R

| Area | R | mltpy today | v0.7.0 |
|---|---|---|---|
| Residuals on interactions | score residuals | refused | yes (#119), plus quantile residuals |
| Bands on interactions | simultaneous, 95 % only | refused | yes (#121), pointwise and simultaneous |
| Censored or ordinal interactions | yes | refused | yes |
| Interaction plus shift, `y \| s ~ x` | yes | no layout for it | yes |
| Fixed coefficients, profile intervals on interactions | `fixed=`; profiles in `tram` | refused | yes |
| Truncated interactions | yes, no check that a maximum exists | refused | last; first to drop |
| PI, ROC between profiles | constant shift only | none | yes, for every model |
| `score_test` | yes | none | yes, shift and scale terms |
| Scaled interactions: predict, simulate | error | works | already ahead |

Two model classes come almost for free afterwards: `Aareg` (works today for exact data and
one covariate) and `cotram` for counts (a thin layer over interval-censored shift fits).

### 2.2 Where mltpy can be better than R

- **Convergence.** On 97 data sets fixed in advance (mostly interactions, all with active
  monotonicity rows), both packages at their defaults:

  | | Reports convergence | Passes mltpy's first-order gate | Reported, but more than 0.001 / 0.1 / 1 nats short |
  |---|---|---|---|
  | mlt 1.8.4 and 1.9.0, default | 97 | 1 | 65 / 36 / 6 |
  | mlt 1.9.0, `activeset_nlminb` by name | 79 | 73 | 3 / 2 / 0 |
  | mltpy, default | 96 | 96 | 0 / 0 / 0 |

  R's own `logLik` confirms the gaps, and an independent check on nine other designs agrees (report
  10, R9). What a fair paper has to add:
  - *The effect is small on moderate designs.* On those nine, R was at most 0.17 nats short;
    coefficients moved by less than 0.05 SE and the CDF by less than 0.005. The gaps above 1 nat come
    from high orders, sparse strata and scale terms. Do not quote "1 of 97" without this.
  - *The cause is one tolerance,* the inner optimiser's `reltol` of 1.5e-8, which `mltoptim()` does not
    expose. mlt 1.9-0's `activeset_nlminb` avoids it on most designs. On untruncated shift models the
    default is fine.
  - *mltpy has losses too.* In 26 stress cases added later, its default verified two lower local maxima.
    Across all 123 cases, slsqp and trust-constr had 12 verified points up to 0.62 nats short on
    flat directions. `verified` means first-order optimal, not "at the maximum".
- **Existence of the maximum.** R is silent as well; `survival::coxph` warns. A linear program
  detects the problem in 1 to 20 ms, and agreed with the truth in 1500 of 1500 random cases (report 10,
  M1). It is exact only for log-concave bases (not Cauchy) without truncation or scaling.
- **Correct where R is wrong.** All confirmed independently in mlt 1.8.4 and 1.9-0 (report 10):
  - `confband()` ignores `level`, and returns a wrong curve without warning on scaled fits, `tram`
    fits included;
  - one-sided p-values of `score_test` ignore the direction; `perm_test` and `robust_score_test` test the
    opposite one;
  - logistic `PI` breaks down near zero (−0.61) and overflows from about 355;
  - with a quadratic x-basis the monotonicity rule accepts a CDF that falls by up to 0.20;
  - right-censored and left-truncated Laplace fits stop, because one condition in the source is repeated by mistake.
- **Reproducible bands.** R's critical value changes from call to call (sd up to 4e-3).

### 2.3 Against the literature

- **mltpy can fill a gap, a narrow one.** We found no coverage study of *maximum-likelihood* intervals for
  a response-varying effect in a transformation model, and none of a simultaneous band for h or for
  the effect. Nearest are Brachem et al. (2026), Sewak and Hothorn (2023) and Bower et al. (2021),
  which the paper must cite. We found no theory for fits with active monotonicity rows.
- **Bands have a clear recipe:** one simultaneous band on h, limits made monotone, then inverted for
  quantiles. By published theorems the last two steps lose no coverage, for a band over the whole
  range of y; a band on a grid only approximates that.
- **"Is the interaction needed?" should not rest on a χ² test.** Chen et al. (2026) advise against
  such tests, and our own measurements agree (2.4). A simultaneous band for the effect as a
  function of y is the better answer.
- Competing methods offer little to copy. Three small ideas fit: quantile residuals (GAMLSS), a
  band for contrasts and a band for quantiles (distribution regression). Conformal prediction,
  neural flows, MCMC and D-calibration do not belong in mltpy.
- **Python has neighbours.** No package covers mltpy's scope, but parts exist: `lifelines` (spline Cox
  with strata), `surpyval`, `gamfit` (penalised, normal base), `qtregpy` (normal base, dormant),
  `liesel-ptm` and `liesel-bctm` (Bayesian), `tramdag` (networks). The defensible claim is
  *unpenalised maximum likelihood with classical inference, a choice of base distributions and general
  covariates*.
- A reviewer may quote two papers that report poor coverage for transformation models. mltpy
  should publish its own coverage table.

### 2.4 Limits to state openly

- **Active monotonicity rows.** At the default order 6 a row binds in most fits (96 % in one
  design). Standard theory for Wald, likelihood ratio and score tests and for bands assumes
  that none does. Effect: `anova()` for "is the interaction needed?" rejected 1.3 % at a
  nominal 5 % (0.5 to 1.0 % in the independent check); a score test of the same
  question rejected 8 to 28 %. Simultaneous bands stayed near or above their level.
- **The Bernstein order matters for densities.** For a Gamma density at n = 1000, nominal 95 %
  intervals covered 56 % at the 5 % quantile with order 6 (the default) and 98 % with order 10.
  Intervals for h stayed near 95 %. Hazards use h′ too, but were not measured.
- **Truncation.** Several local maxima are the rule, and the supremum can lie at infinity.
- **Exponential base.** Interaction standard errors are set by R's ridge today (about 378 each at the default
  order). Fixable for one-hot bases.

## 3. Where the reports disagreed

| Question | Positions | Decision |
|---|---|---|
| Layout before #119 and #121? | 02: yes, write them once. 08: no, they are independent | **#119 and #121 first**, but reading h only through `FittedTransformation`. The β block then changes one module, not the two methods |
| Score test "shift only" against the interaction | 08: v0.7.0. 03: not as it stands | **Not in v0.7.0.** 08 used order 3. At order 6 the test rejects 8 to 28 % at a nominal 5 %, and leaving out fits with active rows does not help (report 10, M8). The contrast band answers the question. A projected version held its level (2.8 to 4.1 %) and is worth a later study |
| Permutation score test | 05: v0.7.0. 03: document it, function later | **Later.** `tram`'s test covers shift and scale terms, not the interaction itself; `scipy.stats.permutation_test` on the residuals gives the same p-value today |
| Which R fit is the reference on interactions? | CLAUDE.md: R is ground truth. 09: R's default is often 0.1 nats or more short | **R's `activeset_nlminb`, kept only where it passes the gate**; otherwise compare at R's θ. CLAUDE.md should say so |
| Truncation in v0.7.0? | 02: after censoring, first to drop. 08: if censoring lands early | **Optional** |
| Polish every SciPy attempt, wider auglag fallback | 09: v0.7.0. ADRs 0012 and 0016 had rejected both | **Measure again, then decide** (T28). The earlier corpora showed no gain, this one does |
| `Aareg` | 04: v0.7.0, last. Others: not named | **Later**, unless pins and censoring land early |

## 4. Order of work

Numbers refer to [tickets.md](tickets.md), which lists the GitHub issue of each. Tickets in one wave can run in parallel unless one blocks the other.

| Wave | Content | Tickets | You could release after it |
|---|---|---|---|
| 0 | Existence check, defects, licence, reference version, solver gaps | T1–T5, T28 | |
| 1 | Residuals and bands on exact data | T6–T9 | yes: today's milestone text |
| 2 | Simultaneous, contrast, quantile bands | T10–T12 | |
| 3 | Censored rows, shift block, pins and profiles, coverage study, truncation | T13–T18 | **yes: the version that matches the goal** |
| 4 | PI and ROC, score test | T19–T21 | |
| 5 | Community files, PyPI, real-data notebook, benchmarks, CI, repository layout | T22–T27, T29 | yes: ready for a JOSS submission on the software side |

Longest chain: T1 → T14 → T15 → T25. T14 and T15 carry most of the effort and most of the
risk. T22, T27 and T29 depend on nothing and can start at any time.

## 5. Not in v0.7.0

- **Next:** `cotram` for counts, then multivariate models (v0.8.0), with `Compris` on top of
  them; `Aareg` and additive or tensor x-bases; exponential base with scaled interactions; CRPS; a
  bootstrap goodness-of-fit test; `mtram`.
- **Never:** ports of `trtf`, `tbm`, `tramvs`; conformal intervals in the API; D-calibration and
  IPCW Brier scores; polynomial x-bases (R's own monotonicity rule fails for them).
- **For v0.8.0, v0.7.0 should prepare:** one evaluator for exact and censored rows, gradients on
  `FittedTransformation`, pins on Θ, constraint code that takes rows instead of basis types, and
  a fixed place for β in the layout.

## 6. Decisions for the maintainer

Bold answers were given on 2027-01-01; the other rows are open.

| # | Question | Recommendation |
|---|---|---|
| 1 | Does the scope in section 4 stand, with truncation as the first item to drop? | **Decided: yes** |
| 2 | What should a fit without a maximum report? | **Decided: `converged=False`, its own verdict and a warning** |
| 3 | How are shift covariates passed next to an interaction? | **Decided: `shifting=`**, as in R's `ctm` (#348) |
| 4 | May exact interaction fits change at rounding level when both paths share one design? | **Decided: yes** (#347) |
| 5 | Should `confband()` stay pointwise by default? | **Decided: yes**, with `simultaneous=True` as an option (#344) |
| 6 | Do PI and ROC count as "inference and diagnostics"? | **Decided: yes** (#353) |
| 7 | Licence: rewrite the translated parts, or GPL? | **Deferred to a separate discussion.** Recommendation: rewrite with SciPy. T4 and T23 wait for it |
| 8 | PyPI release with v0.7.0 instead of v1.0.0? | yes |
| 9 | Is there research, even unpublished, that uses or could use mltpy? | **Answered: no.** JOSS is therefore not realistic with v0.7.0 alone, see below |
| 10 | Is `activeset_nlminb` the R reference for interaction fits? | **Decided: yes**, see section 3 |
| 11 | Report the R defects to the authors, and ask about cooperation on the paper? | yes; they are now confirmed. You would write to them. pyhctsa, a port JOSS accepted in 2026, had the original author on the paper |
| 12 | Move `research/` out of this repository? | yes, before a JOSS submission. About 80 % of all inserted lines date from 1 to 3 November, nearly all in `research/`, and JOSS checks for such bursts. This folder should follow the same decision |

**What answer 9 means for JOSS.** The missing piece lies outside the code, and no ticket closes it. The
way we can influence most is a citable preprint that fits its models with mltpy. The coverage study
(T13) is a candidate, because we found no such study in print. An analysis of real data would be
stronger evidence, since a study of the method's own intervals may be read as validation of the
software. Neither is a guarantee: on 2026-12-30 JOSS turned down a package for too little research
impact. v0.7.0 does not have to wait for this.

## 7. Reports

| File | Topic |
|---|---|
| [01](01-r-inference-interaction.md) | Bands, residuals and other inference in R |
| [02](02-interaction-restrictions.md) | Censoring, truncation, shift block, pins, x-bases |
| [03](03-tests-and-effect-measures.md) | Score and permutation tests, PI, ROC |
| [04](04-r-ecosystem.md) | Other tram models, the R ecosystem, preparation for v0.8.0 |
| [05](05-literature-transformation-models.md) | Transformation-model literature since 2018 |
| [06](06-competing-methods.md) | Competing methods |
| [07](07-joss-python-licence.md) | JOSS, Python packages, licence inventory |
| [08](08-feasibility.md) | Cost in the mltpy code, reliability audit |
| [09](09-mlt-1.9-and-convergence.md) | mlt 1.9-0 and the convergence comparison |
| [10](10-verification-code.md) | Independent check of the code and R claims |
| [11](11-verification-sources.md) | Independent check of papers, JOSS rules and licence facts |

Scripts are in `probes/`, numbered like the reports.
