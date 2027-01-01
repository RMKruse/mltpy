# 07 JOSS readiness, the Python landscape, and a licence inventory

> **Corrected by the independent check** ([report 11](11-verification-sources.md)). Section 1: research use is a gate, and the developers' own use counts; outside engagement is expected but is no gate (J1). Section 2.1: the benchmark route was removed on 2026-07-16, not 2026-12-30; JOSS also checks how inserted lines are spread over time (J2); software for solved problems is accepted if it cites prior work (J5). Section 3: add `gamfit` and `qtregpy`; `lifelines` fits one smooth baseline per stratum; `tramdag` computes Wald intervals in a notebook; `liesel-ptm` covers all censoring types (J6, J7). Section 3.3, item 3: use the narrower claim in J7.

Author: `joss-python`. Web pages read on 2026-12-31 and 2027-01-01. mltpy at
`9d19150` (main, v0.6.0). Section 4 states facts and is not legal advice.

## 1. Summary

- **JOSS would most likely desk-reject mltpy today, and no feature fixes that:**
  it requires use in research and outside engagement; neither is on record.
- **A port must show what it adds.** JOSS rejected a reimplementation for this
  reason on 2026-12-30.
- v0.7.0 needs a working install route, repaired community files, a real-data
  example, current benchmarks and a licence decision (§2.4).
- **No Python package I found covers mltpy's scope,** but `surpyval` and
  `lifelines` fit smooth-baseline survival models with interval censoring.
- **`_spline.py` contains translated GPL R code.** SciPy can replace it (§4.4).

## 2. JOSS

### 2.1 What JOSS asks for now

Sources: the docs at `joss.readthedocs.io/en/latest/` (`submitting`,
`review_criteria`, `review_checklist`, `paper`, `policies`), and the same files
on the `main` branch of `openjournals/joss` at `be1cc8a` (2026-12-30). **The two
differed when I read them:** readthedocs still offered "credible near-term
significance (benchmarks, reproducible materials)" as an alternative to
realised impact; commits `7725ba5` and `4401a08` (2026-12-30) delete it. I use
the newer text.

Pre-review gates; failing any one means desk rejection (`submitting.md`,
"Pre-review screening criteria"; `editing.md`, lines 17–32):

| Gate | Text | Changed |
|---|---|---|
| Public history | "public for more than six months prior to submission, with active development spanning that period"; automated checks on commit distribution | 2026-03-15 |
| Research impact | "evidence that the software is being used for research — at minimum by the developers themselves, and ideally by others"; "Aspirational statements about future use are not sufficient" | 2026-03-15 |
| Open-source practice | Single-author projects: commit history, tagged releases or changelog, tests and CI, documentation, CONTRIBUTING, "stated support or governance expectations" | 2026-03-15 |
| Iterative development | Refined "through use and feedback over time", not "a single burst of commits" | 2026-03-15 |

Further rules:

- Contributions and use "from individuals beyond the original team, across
  organizations, is **expected**" (since 2026-12-08; before: "especially
  welcome, though not essential").
- Paper: `paper.md` plus `.bib`, 750–1750 words. Required sections: Summary,
  Statement of need, State of the field (with a "build vs. contribute"
  justification), Software design, Research impact statement, AI usage
  disclosure; also acknowledgement of funding and references with full DOIs.
- No API documentation in the paper and no new research results.
- AI: use is allowed. The disclosure must name tools and versions, where they
  were used, and the scope, and must confirm that human authors reviewed the
  output and made the core design decisions. AI may not write the conversation
  with editors and reviewers. Incomplete disclosure can lead to rejection.
- "Substantial scholarly effort", once measured as about three months of work,
  was dropped as a test in January 2026 in favour of impact, design and open
  practice ([JOSS blog](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future);
  read through a summarising tool).
- Licence: an OSI-approved licence in a plain-text file. Authors are
  "fully responsible for the … licensing … compliance of all submitted
  materials". I found nothing about derived or ported code in the docs.
- After review: a tagged release and an archive (Zenodo or similar), with the
  *version* DOI, and title, authors and licence matching the paper.

### 2.2 How the rules are applied

Review threads at `github.com/openjournals/joss-reviews/issues/<n>`.

| n | Paper | Outcome | What was asked |
|---|---|---|---|
| 11047 | dte_adj, distributional treatment effects, Python | accepted 2026-10-16 | Explicit build-vs-contribute paragraph; *why* this architecture and not another; the disclosure must say whether AI drafted the paper; more tests of statistical correctness against simple baselines (one bug found); docs on missing values; cite the R package it compares with |
| 10604 | StatsPAI, econometrics with R/Stata parity | accepted 2026-09-03 | Reviewer: "The weakest point remains independent scholarly adoption"; ran the full suite (17 failures); compare with `statsmodels` + `linearmodels`; say why it is a separate package; design section should admit costs. Editor: do not cite work in preparation. Single main author, short history |
| 10581 | **pyhctsa, port of the MATLAB package hctsa** | accepted 2026-07-06 | Reviewer could not find the parity harness: include script, reference data and a list of known deviations. CONTRIBUTING had gaps; versions in `pyproject` and `CITATION.cff` differed. Confirm the contribution of the co-author, who **wrote the original package**. Licence GPL-3.0 |
| 2241 | Hypothesize, robust statistics after Wilcox's R functions, BSD-3 | accepted 2020-06-19 | Three minor points on testing; DOIs. The author of the R functions **is co-author**. Predates the current rules |
| 1169 | scikit-posthocs, analogue of R `PMCMRplus` | accepted 2019-04-14 | Predates the current rules |
| 11619 | Phentax, JAX version of a waveform model that exists in Python | **rejected 2026-12-30** | "not sufficiently *more* significant that phenomxpy itself" |
| 11663 | dfcosmic, already reviewed by pyOpenSci | **rejected 2026-12-30** | "still doesn't demonstrate enough research impact"; wants "published papers or preprints" or external issues and PRs. Papers in review did not suffice |
| 11574 | Sleep Scoring App, about 30 users in other labs | **rejected 2026-12-10** | "any citable records?"; resubmit "when you have a paper out". Whether signed letters from users count is under discussion among the editors (2026-12-17) |
| 11788 | CMBLensing.py | **rejected 2026-12-15** | "relatively short history, limited collaborative practice and lack of demonstrated research impact" |

StatsPAI and dte_adj were submitted before the December tightening. The
December rejections are the better guide.

I found no JOSS paper since 2021 that ports an R package to Python, and no
review thread that discusses the licence of a port. In both ports with an
identifiable original author, that author is on the paper.

### 2.3 Audit of mltpy

| Item | State | Evidence |
|---|---|---|
| Public ≥ 6 months | Met since 2026-10-06, if public from creation | Repository created 2026-04-06 (GitHub API). The API does not show since when it was public; a commit of that day says "Move Repo to Github Public Profile" |
| Activity spans the period | **Weak** | Commits per month: Apr 26, May 18, Jun 17, **Jul–Sep 0**, Oct 50 (all on the 31st), Nov 109, Dec 127. 82 % fall in the last nine weeks |
| Used in research | **Missing** | No paper, preprint or named project in README or docs. If the maintainer has used it, that is not on record |
| Outside engagement | **Missing** | 0 stars, 0 forks; issues 282 closed + 13 open, PRs 41, all by one account |
| Releases, changelog | Met | Six GitHub releases, v0.1.0 to v0.6.0; `CHANGELOG.md` |
| Tests, CI | **Strong** | 2,715 test functions in 104 files; coverage gate 95 %; Linux and macOS; a job that validates against R; green on `9d19150` |
| CI breadth | Gap | Python 3.12 only, no Windows, no lowest-versions job, although `requires-python = ">=3.12"` and `numpy>=1.24`. `ruff format` is not checked |
| Licence file | Met | `LICENSE` (MIT). See §4 |
| Install route | **Broken** | README, `docs/installation.rst` and SECURITY.md name PyPI; `pypi.org/pypi/mltpy/json` is 404, and it is not on conda-forge. `release.yml` builds but never uploads. The v0.6.0 wheel on GitHub works: I ran the README quick start from it |
| Statement of need | Partial | README says what mltpy does, not for whom or why Python |
| Example usage | Partial | Seven notebooks, **all on simulated data**; JOSS says "ideally to solve real-world analysis problems" |
| API documentation | Good | 108 public classes, functions and methods; 5 protocol methods lack a docstring. Only 21 carry a runnable example; `fit`, `vcov`, `residuals` and `CensoredData` do not |
| Contributing | **Out of date** | `CONTRIBUTING.md` clone URL is a 404 (`rene-marcel-kruse/mltpy`); it describes "six modules" where there are 18 |
| Reporting issues, support | **Missing** | No "how to get help", no issue templates, Discussions off |
| Code of conduct | Incomplete | A cut Contributor Covenant: no contact, no enforcement, and no attribution section, which the original has |
| SECURITY.md | Out of date | Supports "0.4.x" |
| `paper.md` | **Missing** | No file of that name |
| State of the field | **Missing** | Nothing in README or docs; §3 is a draft |
| Software design | Material exists | 19 ADRs are far more than JOSS needs |
| AI disclosure | **Missing** | Commit trailers name Claude Opus 4.7 and 4.8 and GitHub Copilot; `CLAUDE.md` and `docs/agents/` are tracked |
| Performance claims | Stale | `benchmarks/results/` is from 2026-05-24, mltpy 0.3.0 against mlt 1.7.4. `benchmarks/README.md` points to a README section that no longer exists. If the paper makes no speed claim, the item is void |
| Archive, DOI | **Missing** | None in `CITATION.cff`; one Zenodo search for "mltpy" returned an empty result; later calls were refused |
| ORCID, affiliation | **Missing** | Not in `CITATION.cff` |
| Clone size | Remark | 13,955 of 15,365 tracked files are in `research/`; the pack is 37 MB |

### 2.4 What is missing, by deadline

**Must be in v0.7.0**

1. Publish on PyPI, or change every install instruction. The milestone
   "v1.0.0 — PyPI Public Release" conflicts with the first.
2. Decide the licence question (§4) *before* the first PyPI upload.
3. Fix CONTRIBUTING (URL, modules), SECURITY and the code of conduct; add
   a support statement and issue templates.
4. At least one notebook on real data that shows the interaction theme.
5. Rerun the benchmarks against current mlt, or remove them.
6. Test Python 3.13 and 3.14 and the lowest supported numpy/scipy.
7. State the parity evidence where a reviewer finds it: how to run
   `validation/`, which R versions, known deviations (exists in
   `docs/dev/implementation-notes.md`). pyhctsa was asked for exactly this.

**Before submission, not tied to a release**

8. A citable use in research: a preprint or paper that fits its models with
   mltpy. This is the critical path.
9. Users outside the project, visible as issues or PRs.
10. Steady public activity for some months after the July–October gap.
11. `paper.md`, `paper.bib`, AI disclosure, ORCID, affiliation, funding.
12. A Zenodo archive with a version DOI.

**Optional:** conda-forge, Windows CI, pyOpenSci review (useful, but dfcosmic
shows that it does not replace impact), examples in more docstrings, moving
`research/` out of the main repository, inviting the author of `mlt` as
adviser or co-author.

## 3. State of the field: Python

Release dates from PyPI, repository facts from the GitHub API, both on
2026-12-31. "Overlap" means the same statistical task.

### 3.1 Transformation models

| Package | Scope | State | Overlap | What it does not do |
|---|---|---|---|---|
| [`tramdag`](https://github.com/tensorchiefs/tramdag) 0.2.0, 2026-12-18, MIT | Each node of a causal graph is a transformation model; PyTorch on `zuko`; interpretable log odds ratios. [arXiv:2503.16206](https://arxiv.org/abs/2503.16206) | Active, repository created 2026-06-11 | Shift terms, varying coefficients, logistic latent, ordinal nodes; per-row scores | Built for causal queries; I found no censoring and no confidence intervals in its docs |
| [`liesel-ptm`](https://github.com/liesel-devs/liesel-ptm), git only, MIT | Bayesian penalised transformation models; optimisation, VI, MCMC. [10.1080/10618600.2026.2703269](https://doi.org/10.1080/10618600.2026.2703269), [arXiv:2609.02662](https://arxiv.org/abs/2609.02662) | Active, last push 2026-12-13; not on PyPI | Location, scale and covariate-dependent shape, right-censored event times: **the nearest to v0.7.0's theme** | Penalised or Bayesian; needs JAX, Python 3.13; no Wald or likelihood-ratio inference found |
| [`liesel-bctm`](https://github.com/liesel-devs/liesel-bctm), git only | Bayesian CTMs by MCMC. [arXiv:2012.11016](https://arxiv.org/abs/2012.11016) | Maintained, last push 2026-12-12; not on PyPI | `a(y) ⊗ b(x)` models | Bayesian; no censoring found by code search |
| [`bernstein-flow`](https://github.com/MArpogaus/bernstein-flow), git only, Apache-2.0 | Bernstein flow for TensorFlow Probability. [arXiv:2004.00464](https://arxiv.org/abs/2004.00464) | Dormant since 2024-10-18 | Same basis | Density estimation with networks; no inference |
| `deeptrafo` (**R** front end, TensorFlow backend), GPL-3.0 | Deep CTMs. [10.18637/jss.v111.i10](https://doi.org/10.18637/jss.v111.i10) | Last push 2025-01-28 | Model class, censoring | Called from R |
| [`zuko`](https://github.com/probabilists/zuko) 1.6.0, 2026-03-10, MIT | General normalising flows, PyTorch | Active | Has a `BernsteinTransform`, citing the same paper | A toolbox for flows: no regression models, no inference |

A GitHub code search for "conditional transformation model" in Python returned
only mltpy, `liesel-bctm` and unrelated projects or applications.

### 3.2 Neighbouring methods

| Package | Scope | Latest release | Overlap and gap |
|---|---|---|---|
| `statsmodels` | General statistics, BSD-3 | 0.15.0, 2026-08-30 | `OrderedModel` ≈ `Polr`; `PHReg` leaves the baseline out of the likelihood. No smooth-baseline distribution model |
| `lifelines` ([10.21105/joss.01317](https://doi.org/10.21105/joss.01317)) | Survival, MIT | 0.30.3, 2026-03-05 | **Strong overlap with `Coxph`.** `CoxPHFitter(baseline_estimation_method="spline")` is Royston–Parmar by full likelihood, with `fit_interval_censoring`, left truncation (`entry_col`), strata, robust errors. Hazard scale only |
| `scikit-survival` | Survival for prediction, GPL-3.0 | 0.28.0, 2026-07-05 | Cox and machine learning, right censoring |
| `surpyval` ([10.21105/joss.03484](https://doi.org/10.21105/joss.03484)) | Survival, MIT | 0.36, 2026-12-27 | **Strong overlap with `Coxph` and `Colr`.** `RoystonParmarRegression(scale="hazard" or "odds")` with any mix of censoring and truncation; Wald, likelihood-ratio and bootstrap bounds. A curve that is not monotone is refused after the fit, not constrained. The probit scale is refused with covariates. Survival times only |
| `gamlss` (`gamlss-python`) | **Port of R `gamlss`, GPL-3.0** | 0.1.0, 2026-06-11 | Distributional regression with a *chosen* family |
| `ondil` | Online GAMLSS, GPL-3.0 | 0.4.8, 2026-05-23 | As above, streaming |
| `NAMpy`, `XGBoostLSS`, `LightGBMLSS`, `ngboost` | Additive, neural or boosted distributional regression | 2025-12 to 2026-12 | Prediction; parametric family; little or no inference |
| `isodistrreg` | Isotonic distributional regression, GPL-2.0+ | 0.6.3, 2026-12-23 | Nonparametric CDFs under order constraints |
| `quantile-forest`, `crepes` | Quantile forests, conformal | 2026-11, 2026-06 | Prediction only |

### 3.3 The gap, stated fairly

Claims the paper must **not** make: that Python has no smooth-baseline
survival regression, or none with interval censoring. `lifelines` and
`surpyval` have both, and `surpyval` was released five days before I looked.

What I did not find in any Python package:

1. One likelihood framework for continuous, censored, truncated and ordinal
   responses with a choice of base distribution (`BoxCox`, `Colr`, `Coxph`,
   `Lehmann`, `Polr`).
2. Monotonicity as a linear *constraint* of a maximum likelihood fit, with a
   check that the reported optimum satisfies the KKT conditions.
3. Response-varying effects, `a(y) ⊗ b(x)`, by maximum likelihood with
   classical inference. This is v0.7.0's theme and the strongest claim, but
   **mltpy only partly supports it today**: on an interaction model, standard
   errors, Wald intervals, `wald_test`, sandwich errors and `estfun` work;
   `confint(type="profile")`, `residuals()` and `confband()` raise
   `NotImplementedError` (`probes/07-interaction-inference.py`), and the
   response must be exact. `liesel-bctm` has the models, but Bayesian.
4. Agreement with R `mlt` as a tested property.

The list rests on package docs, a GitHub code search and two web searches; it
is not proof of absence.

Where others lead: `liesel-ptm` in penalised and Bayesian estimation,
`tramdag` and `deeptrafo` with networks, `lifelines`, `surpyval` and
`scikit-survival` in survival tooling, and R itself in breadth (`tram`,
`tramME`, `trtf`, `tbm`).

"Build vs. contribute": the reference implementation is in R; `lifelines` and
`surpyval` are survival packages, and a constrained likelihood for general
responses is outside their stated scope. The Phentax decision means the paper
must also say what mltpy adds to R. The independent convergence check (ADRs
0015, 0018) is the best documented candidate; whether R has an equivalent is a
question for the R-side reports.

A new kind of competitor: `r2py` (Cai and Li,
[arXiv:2608.16911](https://arxiv.org/abs/2608.16911), 2026-07-12) converts R
packages to Python with language models, so far KernSmooth and rpart. "A port
that matches R" is becoming cheap, which again puts the weight on added value.

## 4. Licence inventory

### 4.1 Licences involved

| Software | Licence | Source |
|---|---|---|
| mltpy | MIT | `LICENSE`, `pyproject.toml` |
| mlt 1.8-4, tram 1.4-7, basefun 1.2-6, variables 1.1-2 | GPL-2 | `DESCRIPTION` |
| alabama 2025.1.0 | GPL (>= 2) | `DESCRIPTION` |
| R `stats` | GPL, version 2 or later | file headers |
| Forsythe–Malcolm–Moler `spline.f`, `seval.f` | **No licence text.** Netlib: "Most netlib software packages have no restrictions on their use but we recommend you check with the authors" | `netlib.org/fmm`, `netlib.org/misc/faq.html` |
| SciPy, NumPy | BSD-3-Clause | |

"Public domain" for the FMM routines is therefore **not confirmed**; I found no
such statement at netlib.

### 4.2 Code in `src/mltpy`

R sources: `wch/r-source`, tag `R-4-6-1`; the files are identical to trunk
`90c9cb7`. Grades: **T** translated code; **A** same algorithm, written
independently; **M** same mathematics only.

| mltpy | R source | Grade | Evidence |
|---|---|---|---|
| `_spline.py:116` `_fmm` | `splines.c:142` `fmm_spline` | **T** | Docstring: "A literal port of the 1-based C loops". Same arrays, order of statements and comments. The C is itself a transcription of FMM's Fortran `spline.f`, statement by statement |
| `_spline.py:185` `_hyman_filter` | `spline.R:64` `hyman_filter` | **T** | Same steps; same names `ss`, `S0`, `S1`, `t1`, `sig`. R credits Simon N. Wood |
| `_spline.py:209` `_spl_coef_conv` | `spline.R:89` `spl_coef_conv` | **T** | Same names `h`, `b0`, `b1`, `cc`, `c1`, `dd`, and the same unusual sign, `y = -diff(y)` |
| `_spline.py:280` `spline_eval` | `splines.c:402` `spline_eval` | **T** in part | The segment walk in the `else` branch repeats the C condition; the vectorised path is new |
| `_spline.py:59, 92, 361, 393` `regularize_values`, `r_seq`, `approx_sorted`, `approx` | `approx.R:26`, `seq.int`, `approx.c:52` | **A** | Same behaviour, numpy code of a different structure; the formula is linear interpolation |
| `model.py:538` `_qmlt_inverse_curve` | mlt `dpq_etc.R:236-252`, in `.invf` | **T**, borderline | About 12 lines follow R's rule step by step, with the same thresholds; error handling and the running maximum are mltpy's |
| `model.py:442` `_qmlt_grid_baseline` | basefun extrapolation, mlt `mkgrid` | **A** | Derived from measured behaviour (docstring) |
| `optimizer.py:1202` `_weighted_ecdf` | mlt `R.R:524` `.wecdf` | **A** | `np.unique` and `bincount` against factor and `tapply` |
| `optimizer.py:1217` `_data_driven_start` | mlt `mlt.R:641` `.mlt_start` | **A** | Same problem, ridge 1e-8 and margin √eps; solved by BVLS in increments, not `quadprog`; retry loop not ported |
| `_covariance.py:615` `_ridge` | mlt `methods.R:60` `vcov.mlt` | **A** | Same three-step rule and λ; own code. The warning sentence "Hessian is not invertible, an approximation is used" is R's wording |
| `_covariance.py:93` `solve_rcond` | R `La_solve` | **A** | Calls the same LAPACK routines |
| `_auglag.py` | alabama `auglag.R` | **A** | Shared: the method, growth 10, shrink ¼, tolerance 1e-7, 50 iterations. Different: objective form, multipliers start at 0 (R: 10), inner solver, stopping rules, bounds, nonlinear block |
| `likelihood.py`, `DistOps` | mlt `loglik.R`, `distr.R` | **M** | Log-space formulas and structure of its own; R uses ratios of densities |
| `basis.py`, `constraints.py` | basefun | **M** | Power form against `dbeta`; difference matrices |
| `_profile.py` | tram `methods.R:267` `profile.tram` (itself from MASS) | **M** | Different search (ADR 0019) |
| `tram.py`, `_transformation.py`, `variables.py` | tram, mlt | **M** | Names, sign conventions and parametrisation |
| `_polish.py`, `_kink.py`, `_convergence.py`, `_attempt.py`, `_rows.py` | none | n/a | No R counterpart |

Check on text: I compared every 8-word sequence in mltpy's code, docs, tests
and reference scripts with those in six R packages (mlt, tram, basefun,
variables, alabama, mlt.docreg; R's own `stats` was not included). Beyond citations, argument names and
code calls, only the warning sentence and one `tram` warning quoted in ADR 0003
matched.

Outside licensing: `_auglag.py:61` says "alabama default: 10" for `rho_init`.
alabama's defaults are `lam0 = 10` and `sig0 = 100` (`auglag.R`, line 7).

### 4.3 Outside `src/`

| Place | What | Shipped in wheel or sdist |
|---|---|---|
| `reference/generate_reference.R:3748` `.vcov_mlt_ladder` | "a verbatim copy of the body of mlt 1.8.4's vcov.mlt" (comment at 3743), about 14 lines | No |
| `research/exp-scaling-r-route/probe.Rout:79-140` | Printed source of `mlt:::.Exponential`, `.mlt_loglik_exact`, `.mlt_score_exact`, `.log` | No |
| `reference/*.txt`, `validation/references/`, `tests/` | Numbers from simulated data and R fits. No R dataset found | No |
| `docs/examples/*.ipynb` | Simulated data; 05–07 read `reference/` files. No R text | No |
| `reference/*.R`, `validation/*.R`, `benchmarks/*.R` | Own scripts that call GPL packages | No |
| `CODE_OF_CONDUCT.md` | Contributor Covenant text without its attribution section | No |

If v0.7.0 adds real data, the licence of each dataset needs the same check:
most R example data comes inside GPL packages.

### 4.4 Options for each translated piece

| Piece | Options |
|---|---|
| `_fmm`, `_spl_coef_conv`, `spline_eval` | (a) Drop them: `scipy.interpolate.CubicSpline` and `CubicHermiteSpline`, BSD-3 (probe below). (b) Rewrite from the FMM book; netlib's terms are unclear. (c) Ask the R Core Team |
| `_hyman_filter` | (a) Rewrite from Hyman (1983), [10.1137/0904045](https://doi.org/10.1137/0904045), one line for monotone data. (b) Adapt QuantLib's filter (BSD-style licence, cites Dougherty, Edelman and Hyman) with its notice. (c) Ask the author R credits, and the R Core Team |
| `_qmlt_inverse_curve` | (a) Rewrite from a written specification. (b) Ask the author of `mlt`, one person for mlt, tram, basefun and variables. (c) Replace the inversion, giving up exact R parity for right-censored quantiles |
| `.vcov_mlt_ladder`, `probe.Rout` | Call `vcov()` through a wrapper; delete the printout or mark both files as GPL-2 |
| Everything at once | License mltpy under the GPL. JOSS accepts it (pyhctsa). Precedents for ports of GPL R code: `gamlss-python` (GPL-3.0, "transcribed") and `r2py_rpart` ("a derivative work", GPL-2 or GPL-3). It binds downstream users |

mlt is "GPL-2" only and R is "GPL-2 or later", which matters for the choice of
GPL version. The history keeps the old code whatever is chosen. v0.6.0, with
`_spline.py`, is already released on GitHub.

**Probe: can SciPy replace the port?** `probes/07-independent-spline.py`,
Python 3.13.13, numpy 2.5.4, scipy 1.18.1. Nothing in `src/` or `tests/` was
edited; `git diff HEAD -- src tests reference` is empty.

- *Method.* Base cubic spline plus two zero-data splines with unit end
  curvature, weighted so that the end third derivatives match FMM's condition;
  the Hyman limiter as `s·clip(s·b, 0, 3·min|S|)`; `CubicHermiteSpline`;
  `numpy.interp` for the inverse.
- *Against R's stored output* (`reference/hyman_*_yout.txt`, 7 cases, 2 to 50
  points): largest difference 2.2e-16.
- *Against `mltpy._spline.hyman_spline`*, imported from the working tree, on up
  to 2,000 random monotone grids: largest difference 1.0e-15.
- *mltpy's own tests.* `probes/07-run-quantile-tests.py` imports the unmodified
  `src/mltpy` of the working tree at `9d19150` and replaces three names of
  `mltpy.model` in memory (`hyman_spline`, `regularize_values`,
  `approx_sorted`). It runs `tests/test_model_quantile_grid.py` and
  `tests/test_model_predict_quantile.py`: **84 passed, 1 failed**. Without the
  patch these two files and `tests/test_spline.py` pass (144 tests).
- *The failure* is `test_model_quantile_grid.py::TestInverseCurve::`
  `test_is_r_approx_table_of_the_hyman_spline`, line 328. It asserts with
  `assert_array_equal` that the table equals the ported `_spline.hyman_spline`
  bit for bit. The arrays differ by at most 1.1e-16 (relative 5.5e-16). It
  compares with the port, not with R.
- *Not covered:* `tests/test_spline.py` tests the port's own functions and was
  not run against the replacement. I had read the R code and the port before
  writing the probe, so it shows feasibility; it is not a clean-room rewrite.

## 5. Candidates for v0.7.0

| Name | What it is | Parity / new | Value: theme / paper | Effort | Risk | Validation | Recommendation |
|---|---|---|---|---|---|---|---|
| Profile intervals, residuals and bands on interaction models | The three methods that raise `NotImplementedError` there | see the inference reports | **high / high**: carries the paper's main claim (§3.3) | see those reports | see those reports | see those reports | v0.7.0; details in the inference reports |
| PyPI release | Upload job, trusted publishing, tested install | n/a | none / blocking | S: `release.yml` builds already | Name could be taken meanwhile; irreversible | Install in a clean environment | v0.7.0, after the licence decision |
| Replace the translated spline | SciPy-based `_spline.py` | parity kept | none / removes a licence question | S: about 45 lines, one test to restate | Last-bit changes in right-censored quantiles | `reference/hyman_*`, quantile tests | v0.7.0 |
| Rewrite `_qmlt_inverse_curve` | From a written specification | parity kept | none / as above | S | As above | Same | v0.7.0, or permission from the author |
| Remove copied R from `reference/`, `research/` | Two places in §4.3 | n/a | none / small | S | None | Regenerate the Laplace block | v0.7.0 |
| Community files | CONTRIBUTING, SECURITY, conduct, support, templates | n/a | none / gate | S | None | Links resolve | v0.7.0 |
| Real-data notebook | Interaction model on a public dataset | parity check in R | high / high | M: data licence, R reference | Data licence | Same fit in R | v0.7.0 |
| Benchmarks | Rerun against current mlt, with interaction fits | n/a | medium / medium | S–M | May look worse than in 0.3.0 | Script and versions in the repo | v0.7.0, or delete |
| CI matrix | 3.13, 3.14, lowest numpy/scipy | n/a | none / medium | S–M: reference tolerances may move | Lower bounds may be wrong | CI | v0.7.0 |
| Parity report page | One docs page: versions, how to run, deviations | parity | medium / high | S: text exists | None | Reviewer can follow it | v0.7.0 |
| `paper.md` + disclosure | Six sections, 750–1750 words | n/a | none / blocking | M | Submitting too early costs about six months | JOSS draft build | Before submission |
| Research use | A paper or preprint using mltpy | n/a | none / **blocking** | L, outside the code | Not under the project's control | Citable | Start now |
| Zenodo archive | Version DOI | n/a | none / needed at acceptance | S | None | DOI resolves | Later; can start with v0.7.0 |
| GPL relicensing | Instead of the rewrites | n/a | none / accepted by JOSS | S | Hard to reverse; limits reuse | n/a | Maintainer's decision |

### Not verified

- When the repository became public; whether mltpy has been used in research.
- `CoxPHFitter` spline fits, `RoystonParmarRegression` and the other packages
  were read (docs, source), not run: nothing was installed.
- The terms of the FMM routines beyond netlib's general statement.
- The JOSS blog post was read through a summarising tool.

## 6. Open questions for the maintainer

1. Is there research that already uses mltpy, even your own and unpublished?
   This decides whether JOSS is realistic in 2027.
2. MIT with the translated parts rewritten, or GPL? Should the author of `mlt`
   be asked, and perhaps invited to the paper, as pyhctsa did?
3. May the PyPI release move from the v1.0.0 milestone to v0.7.0?
4. The disclosure must list AI tools with versions and affirm human review.
   Can you state that, and with which tools?
5. Is the statement of the gap in §3.3 the one the paper should defend, that
   is, interaction models with classical inference rather than survival?
6. Was the repository public from 2026-04-06, and why the July–October gap?
7. Who are the paper's authors, and with which affiliation?
