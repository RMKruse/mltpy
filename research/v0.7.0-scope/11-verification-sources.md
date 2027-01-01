# 11: Independent check of the sources (reports 05, 06, 07)

Checker: `verify-sources`. Pages opened 2026-12-31 and 2027-01-01; mltpy at `9d19150`.
I read the primary source for each claim and tried to refute it. Facts only, no legal advice.
Scripts: `probes/11-lifelines-strata.py`, `probes/11-commit-windows.py`.

## Verdicts

| Claim | Verdict |
|---|---|
| J1 JOSS needs research use and outside engagement; alternative route removed 2026-12-30 | CONFIRMED WITH CHANGES: use is a hard gate, and the developers' own use counts; outside engagement is expected but is no gate; the route went on **2026-07-16**, 2026-12-30 was a clean-up |
| J1b "would most likely be desk-rejected" | CONFIRMED WITH CHANGES: fair *on the public record*; private research use shown to the editors could change it |
| J2 six months of public history | CONFIRMED WITH CHANGES: the length is met; "active development spanning that period" is doubtful |
| J3 Phentax "not sufficiently more significant" | CONFIRMED WITH CHANGES: a scope query, not a review; only partly comparable |
| J4 AI disclosure | CONFIRMED |
| J5 licences and ports | CONFIRMED WITH CHANGES: 07 misses the passage that allows software for already solved problems |
| J6 lifelines | CONFIRMED WITH CHANGES: it also fits stratum-specific smooth baselines |
| J6 surpyval | CONFIRMED |
| J6 liesel-ptm | CONFIRMED WITH CHANGES: left and interval censoring too |
| J6 tramdag | CONFIRMED WITH CHANGES: version and date mixed up; "no confidence intervals in its docs" is REFUTED |
| J6 ondil | CONFIRMED |
| J7 no Python package covers mltpy's scope | CONFIRMED WITH CHANGES: true as worded, but 07 misses **gamfit** and **qtregpy** |
| L1 grading of `_spline.py`, `_qmlt_inverse_curve`, five "independent" samples | CONFIRMED |
| L2 licence statements | CONFIRMED |
| P "no coverage study of response-varying effects or simultaneous bands in CTMs" | **REFUTED as worded**; a narrower sentence holds |
| P other papers of 05 and 06 | Mostly CONFIRMED; eight need a change (list below) |

## Corrections the reports need

**Report 05**
1. §1 point 1, §2.2 line 80, table line 167 ("none published"), and README §2.3: replace by
   "I found no coverage study of maximum-likelihood intervals for a response-varying effect in
   a CTM, and none of a simultaneous band for h or β(y). Nearest: [BWK26] (Bayesian
   tensor-product CTM, pointwise CDF intervals), [SH23] (uniform ROC bands) and Bower et al.
   (2021) (time-dependent effects in flexible parametric survival models)."
2. Line 94: the worst Wald size is **0.111** (15 covariates). 0.104 belongs to 1 covariate.
3. Line 97: permutation sizes span **0.046** to 0.056. The test is for a *marginal treatment
   effect* under randomisation. Its use for an interaction is the report's own step.
4. Line 140, quote [STH26] exactly: "the order P − 1 must be chosen in a data-driven way, for
   example for density estimation".
5. [MCHM22]: "the active rows are those of the true parameter" is **not stated** in the preprint.
   The proof needs it silently. Write "implicitly assumes".
6. [CKK24]: add "nonlinear *shift* effects in a linear Gaussian CTM, 100 replications"; BCTM is
   "mostly" at 95 %, not always.
7. [CSSZHB26]: add the setting (n = 500, 30 covariates, GLM and Cox models, no CTM). The χ² test
   failed in the non-normal settings only. The evidence for CTMs is report 03's probe.
8. [THLHS20]: add "correct probit link, normal errors".
9. [SHR26]: the example's interaction is with a covariate; the paper does not discuss strata.

**Report 06**
1. §2.2 (line 79) says `anova(shift, interaction)` "already answers the main question"; 05 and 03 say that
   test is not safe. Align 06 with them.
2. §2.4: [D25] needs a model of the *probability of being uncensored*, not of the censoring
   times: "our methods' validity relies on accurate estimation of the fully observed e, rather
   than the partially observed T or C".
3. §3: Liesel-PTM covers right, left and interval censoring.
4. References: [BWK26] now has a journal version (JCGS, 10.1080/10618600.2026.2703269) with a
   longer title; [HBZ26] is at v4 (2026-04-24).
5. Inverted quantile bands: the theorem needs a band over the *whole* y range. A band on a grid
   covers the grid points only.

**Report 07**
1. §1, first bullet: "JOSS would most likely desk-reject mltpy on today's public record: no
   research use is documented. The developers' own use counts, even in unpublished work, if it
   is shown to the editors. Outside engagement is expected, and weighed in review."
2. §2.1: the alternative route left the submission page on 2026-07-16 (PR 1554, `8aabc87`).
3. §2.1: add the "novel software" passage (J5) and the automated commit-distribution check (J2).
4. §3.1 tramdag: 0.2.0 is of 2026-06-12. The version of 2026-12-18 is the pre-release 1.0.0rc5.
   Its docs contain a notebook with standard errors and Wald intervals that match `tram::Colr`.
5. §3.1: add `gamfit` and `qtregpy`. §3.2 lifelines: add stratum-specific baselines.
6. §3.3 item 3: new wording under J7.

**README**
1. §1 point 6 and §2.3 first bullet: as 07.1 and 05.1 above.
2. §2.3 second bullet: "lose no coverage" holds for a band over the whole y range.

---

## J. JOSS

Sources: `openjournals/joss`, `main` at `be1cc8a` (2026-12-30), files `docs/submitting.md`,
`review_criteria.md`, `policies.md`, `editing.md`; <https://joss.readthedocs.io/en/latest/submitting.html>.

### J1. Research use

Gate: "There **must be evidence that the software is being used for research** — at minimum by the
developers themselves, and ideally by others. Acceptable signals include: references in published
papers or preprints, documented adoption by other research groups, or clear integration into
research workflows. Adoption in currently private workflows (e.g., not shared publicly before an
experiment's first papers and/or data releases) is acceptable but must be demonstrated to the
editorial team. Aspirational statements about future use are not sufficient".

- **Outside engagement is not a gate.** The page lists "Community engagement beyond the authors" as a "Strong positive
  signal (not a gate, but counts in your favour)". It is still expected: "Demonstration of
  contributions, engagement, and use from individuals beyond the original team, across
  organizations, is expected" (`f9eebbd`, 2026-12-08). `review_criteria.md` rates "Single author
  with no evidence of community engagement, external use, or collaborative input" as "Not acceptable".
- **The removed route.** PR [1554](https://github.com/openjournals/joss/pull/1554), merged
  2026-07-16, deleted "or credible near-term significance demonstrated through comparative
  benchmarks and reproducible reference materials". PR
  [1616](https://github.com/openjournals/joss/pull/1616), merged 2026-12-30, removed leftovers in
  three other files. Some remain: `review_criteria.md` still rates "strong benchmark results with
  reproducible materials" as Good.
- **Is "most likely desk-rejected" too strong?** No, if no research use can be shown: "A
  submission that fails any one of these will receive a desk rejection, but can be resubmitted
  once the gaps are addressed." Practice agrees: issue 11663 was turned down because it "still doesn't
  demonstrate enough research impact to be in scope". Issue 11574 shows that editors also ask
  for citable records of *external* use.
- The JOSS blog of 2026-01-05 reads as 07 says. Its "credible near-term significance" is superseded.

### J2. Public history

"The repository must have been public for more than six months prior to submission, with active
development spanning that period. A repository made public immediately before submission, or one
showing development concentrated into a few days or weeks, will not be accepted. We run automated
checks on commit distribution — a repo dump is not a history."

| Fact (GitHub API, `git log origin/main`) | Value |
|---|---|
| Created | 2026-04-06, so almost nine months |
| Commits by month | Apr 26, May 18, Jun 17, Jul to Sep 0, Oct 50 (all on the 31st), Nov 109, Dec 127 |
| Gap | 2026-06-03 to 2026-10-31, 149 days, no issues or pull requests from July to September |
| Since 2026-10-31 | 82 % of all commits |
| Contributors, stars, forks | 1, 0, 0 |

- The gap alone is "OK": "Development spanning 6+ months but with sporadic or bursty activity".
  "All or most commits concentrated in the last few weeks before submission" is "Not acceptable". More months of
  steady work repair this.
- **New:** the JOSS bot reports the share of inserted lines in the top three 48-hour windows. My
  estimate: **79 %** of all insertions fall into the window from 2026-11-01, almost all in
  `research/`. For `src/` and `tests/` alone the top window holds 15 %. Phentax got a warning
  at 42 %. This is a good reason to move `research/` out of the repository, or to explain it.
- NOT CHECKED: whether the repository was public from its first day.

### J3. Phentax

<https://github.com/openjournals/joss-reviews/issues/11619>, closed 2026-12-30: "The consensus among
the wider editorial board is that Phentax is not currently in scope for JOSS, principally because
it is not sufficiently _more_ significant that phenomxpy itself." It continues: as Phentax develops
features beyond phenomxpy "and these specific features start being used by the community, you're
welcome to resubmit".

- Comparable: a re-implementation; the first concern raised was missing research impact.
- Not comparable: Phentax re-implements a *Python* package. mltpy crosses languages.
- Counter-example: pyhctsa, a port from MATLAB, was accepted on 2026-07-06 (issue 10581), with the original author as co-author.
- NOT CHECKED: issues 11047, 10604, 2241, 1169 in 07's table.

### J4. AI disclosure

`submitting.md` demands "**Tool use:** The tools/models used (and versions) and where they were used
(code, paper text, docs)", the "nature and scope of assistance", and "Authors must assert that
human authors reviewed, edited, validated **all** AI-assisted outputs and made the core design
decisions." `policies.md`: conversational AI use with editors and reviewers "is **not permitted**,
except for translation support"; "Incomplete or inaccurate AI disclosures constitute ethical
violations with consequences ranging from desk rejection to institutional notification."

### J5. Licences and ports

- An "OSI approved license" in a plain-text file. "Authors remain fully responsible for the
  accuracy, originality, licensing, and ethical/legal compliance of all submitted materials."
- Nothing on derived or ported code in six docs pages.
- Missed by 07: "Submissions that implement solutions already solved in other software packages are
  accepted into JOSS provided that they meet the criteria listed above and cite prior similar
  work." On the other side: "We particularly value work that builds upon or extends existing
  software ecosystems rather than reinventing solutions where quality alternatives already exist".
- So "a port must show what it adds" describes practice. It is not a written rule against ports.

### J6. The five packages

- **lifelines 0.30.3** ([docs](https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html)).
  Spline baseline by full likelihood, `fit_interval_censoring`, `entry_col`, `strata`: confirmed.
  **With `strata`, each stratum gets its own spline terms next to one shared β**
  (`coxph_fitter.py`, `_fit_model_spline`): a response-varying effect of a grouping variable plus
  a shift, with standard errors. Probe, true slopes of log H in log t 1 and 2:

  ```
  right-censored strata=s   x 0.525 (0.053)   s0_phi1_ 0.962 (0.101)   s1_phi1_ 1.950 (0.174)
  ```

  Limits seen: the strata share one intercept, so the fit depends on the unit of time (log-likelihood −362.3 against −374.3
  for time × 10, same data). `cluster_col` is refused. My one interval-censored data
  set did not converge, stratified or not; I did not look for the reason.
- **surpyval 0.36** ([source](https://github.com/derrynknife/SurPyval/blob/HEAD/surpyval/univariate/regression/royston_parmar_regression.py)).
  "every kind of censoring … and left and right truncation"; "every bound (Wald, likelihood ratio
  and bootstrap, conditional on the knots)"; `scale="normal"` "is not available with covariates";
  a falling curve raises `FallingCurveError` after the fit (after one retry). No strata in this class.
- **liesel-ptm** ([guide](https://github.com/liesel-devs/liesel-ptm/blob/main/docs/guides/censored.md)).
  Bayesian or penalised, Python 3.13, not on PyPI, no Wald or likelihood-ratio code found:
  confirmed. Correction: "For left or interval censoring, encode the known log-time bounds with
  `left_censored` or `interval_censored`."
- **tramdag** ([releases](https://github.com/tensorchiefs/tramdag/releases),
  [notebook](https://github.com/tensorchiefs/tramdag/blob/main/notebooks/classical_fit_tram_dag.py)).
  No censored likelihood found: confirmed. `fit_classical` fits all-linear-shift nodes, "a Colr model (R's
  `tram::Colr`)", by maximum likelihood. The notebook defines `ls_conf_int`, "Give Wald
  intervals for the linear-shift coefficients", and checks the standard errors against `Colr` to
  1e-3. The function is in the notebook, not in the package. `I("X1")` lets the whole
  transformation depend on `X1` through a network.
- **ondil 0.4.8.** Online GAMLSS with CRPS; a code search finds neither "standard error" nor
  censoring. Confirmed.

### J7. My own search

PyPI names, GitHub repository and code search, arXiv API, five web searches. I found no Python
version of `mlt`, `tram` or `deeptrafo` other than mltpy. Two packages are missing in 07:

| Package | What it does | Gap to mltpy |
|---|---|---|
| [`gamfit`](https://github.com/SauersML/gam) 0.1.280, 2026-12-21, AGPL-3.0-or-later, on PyPI | `family="transformation-normal"`: "Conditional transformation model: estimate h(y\|x) such that h(Y\|x) ~ N(0,1)", I-splines in y ⊗ any covariate design, exactly monotone | Smoothness penalty (REML); normal base only; no censoring in this family's files; its docs offer prediction limits and posterior draws, "no interval for the mean". Its survival family has a flexible baseline |
| [`qtregpy`](https://github.com/diego-lda/qtregpy) 0.1.2, 2023-11-26, MIT, on PyPI | Spady and Stouli, "Gaussian Transforms Modeling and the Estimation of Distributional Regression Functions" ([arXiv:2011.06416](https://arxiv.org/abs/2011.06416)): x ⊗ y terms, Gaussian base, maximum likelihood by convex duality | Dormant; exact data; the README promises inference, but I found no covariance or interval code |

Replace 07 §3.3 item 3 by: "Response-varying effects by *unpenalised maximum likelihood with
classical inference*, for a choice of base distributions and **general covariates**. Parts exist:
`lifelines` (strata in a spline Cox model, with standard errors), `qtregpy` (Gaussian base, no inference found),
`gamfit` (penalised, normal base), `liesel-bctm` and `liesel-ptm` (Bayesian), `tramdag` (networks)."
Items 1, 2 and 4 of that list survived my search. The paper should cite gamfit and qtregpy.

## L. Licences

### L1. Grading

| mltpy | Original | 07 | Mine |
|---|---|---|---|
| `_fmm` | `splines.c` `fmm_spline` | T | T: same 1-based arrays, order of statements and comments; the docstring says "A literal port of the 1-based C loops" |
| `_hyman_filter` | `spline.R:64` | T | T: same names and steps |
| `_spl_coef_conv` | `spline.R:89` | T | T: same names, same `y = -diff(y)` |
| `spline_eval` | `splines.c:402` | T in part | agree: same segment rule and Horner form; search by `searchsorted`, the path for ordered points is new |
| `_qmlt_inverse_curve` | mlt `.invf`, `dpq_etc.R:206` ff. | T, borderline | agree: same √eps removal rule and order of steps; vectorised mask, running maximum and errors are mltpy's |
| `_weighted_ecdf` | mlt `.wecdf` | A | A. R's own comment says "from: spatstat::ewcdf" |
| `_data_driven_start` | mlt `.mlt_start` | A | A: same problem and constants, other solver (BVLS, not `quadprog`) |
| `_ridge` | `vcov.mlt` | A | A, but the warning sentence is R's wording |
| `_auglag.py` | alabama `auglag.R` | A | A: constants shared, structure different |
| `solve_rcond` | R `La_solve` | A | A: calls LAPACK `dgetrf` and `dgecon` |

- The R functions are in `R/spline.R`, as 07 says, not in `splinefun.R`. Its header credits Simon N. Wood; R's
  `COPYRIGHTS` file lists "In part, Copyright (C) 2002 Simon N. Wood".
- I also read the Fortran original ([netlib](https://www.netlib.org/fmm/spline.f)). The arithmetic is the
  same in all three. Where C and Fortran differ, `_fmm` follows the C: "Gaussian elimination" and "Backward
  substitution" as comments (Fortran: "forward elimination", "back substitution"), short inputs handled first. Netlib gives no licence: "Most
  netlib software packages have no restrictions on their use but we recommend you check with the
  authors to be sure" ([FAQ 2.3](https://www.netlib.org/misc/faq.html)).
- 07's side finding holds: alabama has `lam0 = 10`, `sig0 = 100` and then rescales `sig0`; the docstring
  "alabama default: 10" for `rho_init` is wrong.
- A search for "port", "mirror", "verbatim" and "literal" in `src/` found no further translated place.

### L2. Licence statements

| Package | `License:` in DESCRIPTION |
|---|---|
| mlt 1.8-4 and 1.9-0, tram 1.4-7 and 1.4-8, basefun 1.2-6 and 1.2-7, variables 1.1-2 | `GPL-2` |
| alabama 2025.1.0 | `GPL (>= 2)` |
| R | "R as a whole is distributed under GPL version 2 or 3: most source files contain a copyright statement allowing use of that file under GPL version 2 or later" (`doc/COPYRIGHTS`). `splines.c` and `spline.R` carry the "version 2 … or (at your option) any later version" header |
| mltpy | MIT (`LICENSE`, `pyproject.toml:10`) |

None of the R packages has an extra licence file.

## P. Papers

**Bibliography.** 34 DOIs at Crossref and 30 arXiv records agree with 05 and 06 in title, authors, year, volume and pages,
apart from the two notes under report 06 above.

### Report 05, the papers that carry its recommendations

| Paper | Verdict | What the source says |
|---|---|---|
| Tian et al. 2020, [PMC7537829](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7537829/) | CONFIRMED, add setting | Table 1: 0.9412, 0.9456, 0.9537, 0.9498 at n = 50, 100, 500, 1000; 10,000 replications, correct link |
| Carlan et al. 2024, [arXiv:2012.11016](https://arxiv.org/abs/2012.11016) | WITH CHANGES | Fig. 5: pointwise MLT intervals for four nonlinear shift functions, n = 100, mostly 0.80 to 0.90 (read from the figure). "the desired 95% level is mostly maintained which is not the case for MLT". Nothing about h or a response-varying effect |
| Ma et al. 2022, [arXiv:1904.06789](https://arxiv.org/abs/1904.06789) | WITH CHANGES | Theorem 2 has the variance as quoted; "Assume there are q active constraints in the MPL *estimate* of θ". Poor coverage at late times "caused mainly by small standard deviations". Published text not read |
| Chen et al. 2026 | WITH CHANGES | "standard global interaction tests based on regression models and using the asymptotic chi-squared distribution cannot be recommended"; the same paper recommends the likelihood ratio test with a bootstrap for non-normal data |
| Wüthrich et al. 2026, [arXiv:2611.22542](https://arxiv.org/abs/2611.22542) | WITH CHANGES | Worst Wald size 0.111 at P = 15 (0.104 at P = 1); permutation 0.046 to 0.056, "maintained the nominal level of 5% across all scenarios" |
| Siegfried et al. 2026 | WITH CHANGES (quote) | Default order 6 is "typically a good compromise" |
| Chernozhukov et al. 2009, [arXiv:0806.4730](https://arxiv.org/abs/0806.4730) | CONFIRMED | Prop. 3: monotonised limits cover at least as often and are no longer, for a simultaneous band and an increasing target |
| Chernozhukov et al. 2020, [arXiv:1608.05142](https://arxiv.org/abs/1608.05142) | CONFIRMED | Theorem 1: inversion loses no coverage; bands for *differences* of quantile functions may be conservative |

Further samples from 05. CONFIRMED: [GMG24], [SKH23], [T26], [LTZS23], [H20], [KSLHP25], [LM19],
[KD26], [HMB18], [BWK26]. WITH CHANGES: [SHR26].

### Does "no coverage study was found" survive?

Not as worded. Two of 05's own sources and one paper it does not list contradict it:

- **[BWK26], Table 1:** "BCTM-TE. A full Bayesian conditional transformation model with tensor
  product terms for all four covariates": coverage 0.650 for pointwise CDF intervals at nominal 0.90.
- **[SH23], Fig. S5:** 90 % *uniform* confidence bands for ROC curves from `tram` models, about 0.85
  to 0.90 with the right base distribution.
- **Bower et al. (2021),** "Capturing simple and complex time-dependent effects using flexible
  parametric survival models: A simulation study", *Commun. Stat. Simul. Comput.* 50(11), 3777–3793,
  [10.1080/03610918.2019.1634201](https://doi.org/10.1080/03610918.2019.1634201). Full likelihood,
  log cumulative hazard scale, effects that vary with time, so close to an interaction CTM with a
  minimum extreme value base, but without a monotonicity constraint. "Coverage for all scenarios was close to 95%, the more complex
  scenarios required larger degrees of freedom to obtain this coverage". It also supports the
  advice to raise the order.

The narrower sentence in correction 05.1 survived four further web searches. That is not proof
of absence: in a paper, write "to our knowledge".

### Report 06

- **CONFIRMED on the text:** [DS96], [GR07], [GR23], [H20] (Lemma 2, Appendix B.5 with "boosting the
  p-value"), [R22], [Z26], [KB19], [B21], [CFM13], [MP19] (Assumption 1, read on the other agent's
  copy), [RW13], [BK26], [CWZ21] (Algorithm 2), [CLR23] and [G24] ("the censoring time is observed for
  every unit"), [HZG21] ("We recommend the use of IDR as a generic benchmark technique"), [LWF21]
  ("RSPs always have the uniform distribution on (0, 1) under the true model"), [SS25], [CKK24], [BWK26].
- **WITH CHANGES:** [D25].
- **Title and bibliographic data only:** [A97], [A00] (the claim is its title), [GPW13], [C23], [Q24], [HBZ26].

## Not checked

Supplement Part C of [CKK24] (n = 500); the published text of [MCHM22]; the four JOSS issues named in
J3; whether mltpy's repository was always public; gamfit, qtregpy, surpyval, tramdag and liesel-ptm by
running them (docs and source only, nothing was installed). "I found no …" always means that, not absence.
