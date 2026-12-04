# Truncated fits start from the data-driven start (#239)

Implementation evidence for
[Truncated fits start from the data-driven start](https://github.com/RMKruse/mltpy/issues/239)
([ADR 0013](../../docs/adr/0013-truncated-data-driven-start.md)). "Before" is
`v0.6.0` at `21fc60f` (linear start, ADR 0007's search set; trust-constr
already has ADR 0012), exported with `git archive`. "After" is the #239
branch. Both ran on the same machine (macOS, Python 3.12, NumPy 2.5.4,
SciPy 1.18.1, single-threaded BLAS), R 4.6.1 with mlt 1.8.4 for the reference.

| Script | Question | Results |
|---|---|---|
| `../../reference/generate_mlt_start_reference.R` | R's pre-lift `.mlt_start` on 8 designs, all seven links | `../../reference/mlt_start/*.json` |
| `corpus.py <label> <solver> <out>` | The 62 truncated spread cases at the default (K = 5, seed 0) | `results/linear_*.json`, `results/datadriven_*.json` |
| `compare.py` | Misses, acceptance, raises and verified regressions | `results/comparison.json` |
| `replay.py` | Do fits that keep the linear start replay bit for bit? | `results/replay_*.json` |
| `cost.py <base_src> <branch_src> <out>` | Time and peak memory on ADR 0007's cost designs | `results/cost.json` |

## R parity of the start

The port (`optimizer._data_driven_start`, BVLS in increments) matches R's
quadprog solution on all 8 reference designs to at most 1.8e-10 relative
(tested at `rtol=1e-6, atol=1e-10`). They cover normal, logistic, both
extreme-value links, exponential, Laplace and Cauchy; weights with a zero
weight, one of them on the smallest response; offsets; ties and heavy ties;
covariates and the covariate-free case; and a truncated response, whose
bounds `pstart` ignores. R's `.mlt_start` cannot build its model matrix from a
truncated `R()` object, so the script passes truncation through `pstart` only.

## Corpus

A miss is a point that is not independently accepted or lies more than 0.01
above the best accepted F of the case over every recorded run (as in
`compare_234.py`). All 62 cases start from the data-driven start (every
truncated corpus case has exact responses).

| Solver | misses / accepted / verified / raises / time (s) | | |
|---|---|---|---|
| | #234 linear K = 5 (`f337eb0`) | before (`21fc60f`) | after (#239) |
| auglag | 26 / 50 / 51 / 0 / 95 | 26 / 50 / 51 / 0 / 92 | **0** / 62 / 57 / 0 / 69 |
| SLSQP | 22 / 59 / 56 / 0 / 7 | 22 / 59 / 56 / 0 / 7 | **3** / 60 / 57 / 0 / 10 |
| trust-constr | 22 / 53 / 54 / 6 / 26 | 19 / 56 / 57 / 0 / 29 | **8** / 54 / 57 / 0 / 24 |

- **Misses.** SLSQP: `features_29_s0`, `joint_shift_06_s1`, `joint_shift_06_s2`.
  trust-constr: `joint_shift_01_s0`–`s2`, `joint_shift_06_s1`, `s2`,
  `joint_shift_09_s0`–`s2`. Nothing newly raises.
- **Failure retries** now run only on the five cases that no tree verifies
  (`features_09_s0`–`s2`, `joint_shift_11_s0`, `s1`); auglag ran them on 12
  cases before.
- **Verified regressions.** Six (case, solver) pairs return a verified F more
  than 1e-4 (the distinct-objective threshold) worse than before, by 2.1e-4
  to 1.4e-3 nats per unit weight, inside the 0.01 miss threshold:

  | Solver | Case | F after | F before | Before, found by |
  |---|---|---|---|---|
  | auglag | `features_27_s0` | −0.329186 | −0.329399 | linear start + radius 1 |
  | auglag | `features_17_s2` | −0.489334 | −0.490770 | linear start + radius 1 |
  | auglag | `features_33_s0` | −0.329070 | −0.329992 | a failure retry around the linear start |
  | SLSQP | `features_27_s0` | −0.329186 | −0.329399 | linear start + radius 1 |
  | trust-constr | `features_30_s0` | −0.308429 | −0.308792 | linear start + radius 0.1 and 1 |
  | trust-constr | `features_14_s0` | −0.326795 | −0.327188 | linear start + radius 0.1 and 1 |

  Each better basin was reached only from a perturbation of the linear start,
  which ADR 0013's set no longer draws; the linear start itself, start 2,
  reaches the shallower basin. The #234 decision evidence (data-driven K = 5
  without the linear start) had 8–10 such regressions per solver, hidden by
  the 0.01 threshold; keeping the linear start removed all but these six.
  Decided with RMKruse: the search set stays as ADR 0013 decided, and these
  are recorded rather than retuned on the corpus they are measured on. The
  ticket's criterion is read as "no new miss and nothing newly raises".
- **Warnings.** Cases with two or more distinct verified objectives, which
  make `fit()` emit `CompetingSolutionsWarning`, go from 5 to 29 (auglag),
  22 to 41 (SLSQP) and 37 to 40 (trust-constr): the linear start now often
  verifies a different basin than the data-driven start.

## Fits that keep the linear start

`replay.py` fits 10 designs with every solver at seed 7 (30 fits, all
verified): untruncated exact, weighted with offset and covariates, pinned,
right-censored, exponential with offsets, scaled, interaction, R's
left-truncated right-censored `ll_trunc_*` fixture, an interval-censored
truncated design, and truncation on a zero-weight row only. Every float of θ,
the log-likelihood, the search records and the counters is bit-identical
before and after.

## Cost

ADR 0007's cost designs (the witness generator, an intercept only or a shift
on two covariates) at the default, one fresh subprocess per cell, the trees
alternating. Time is one fit after a warm-up; memory is the tracemalloc peak.

| Design | n | Solver | time before → after (s) | peak MiB before → after | F before → after | verified |
|---|---|---|---|---|---|---|
| intercept | 100 | auglag | 4.65 → 3.08 (0.66×) | 0.1 → 0.2 | −0.302664 → −0.335037 | yes → yes |
| intercept | 100 | SLSQP | 0.18 → 0.14 (0.78×) | 0.1 → 0.1 | −0.306275 → −0.335037 | yes → yes |
| intercept | 100 | trust-constr | 0.38 → 0.28 (0.73×) | 0.1 → 0.1 | −0.335037 → −0.335037 | yes → yes |
| intercept | 1,000 | auglag | 11.06 → 1.73 (0.16×) | 0.9 → 1.0 | −0.323367 → −0.330838 | no → yes |
| intercept | 1,000 | SLSQP | 0.18 → 0.22 (1.22×) | 0.9 → 1.0 | −0.325294 → −0.330838 | yes → yes |
| intercept | 1,000 | trust-constr | 0.54 → 0.24 (0.46×) | 0.9 → 1.0 | −0.330838 → −0.330838 | yes → yes |
| intercept | 10,000 | auglag | 16.31 → 2.71 (0.17×) | 8.2 → 9.5 | −0.343979 → −0.345597 | yes → yes |
| intercept | 10,000 | SLSQP | 0.43 → 0.49 (1.13×) | 8.2 → 9.5 | −0.345645 → −0.345597 | yes → yes |
| intercept | 10,000 | trust-constr | 0.94 → 0.60 (0.63×) | 8.2 → 9.5 | −0.345645 → −0.345597 | yes → yes |
| shift | 100 | auglag | 4.81 → 3.32 (0.69×) | 0.2 → 0.2 | −0.351756 → −0.399224 | yes → yes |
| shift | 100 | SLSQP | 0.23 → 0.20 (0.85×) | 0.1 → 0.2 | −0.357260 → −0.399224 | yes → yes |
| shift | 100 | trust-constr | 0.49 → 0.43 (0.88×) | 0.1 → 0.2 | −0.399224 → −0.399224 | yes → yes |
| shift | 1,000 | auglag | 21.36 → 3.30 (0.15×) | 1.0 → 1.1 | −0.346777 → −0.369938 | no → yes |
| shift | 1,000 | SLSQP | 0.25 → 0.29 (1.15×) | 1.0 → 1.1 | −0.363347 → −0.369938 | yes → yes |
| shift | 1,000 | trust-constr | 0.50 → 0.31 (0.62×) | 1.0 → 1.1 | −0.369938 → −0.369938 | yes → yes |
| shift | 10,000 | auglag | 15.19 → 6.04 (0.40×) | 9.4 → 10.7 | −0.380780 → −0.383117 | yes → yes |
| shift | 10,000 | SLSQP | 0.66 → 0.77 (1.17×) | 9.4 → 10.7 | −0.380780 → −0.383117 | yes → yes |
| shift | 10,000 | trust-constr | 1.16 → 0.75 (0.65×) | 9.4 → 10.7 | −0.383117 → −0.383117 | yes → yes |

- auglag gets 1.4–6.7× faster and verifies the two n = 1,000 fits it left
  unverified. SLSQP gets up to 1.22× slower on these sub-second fits;
  trust-constr gets faster everywhere.
- Peak memory grows by at most 1.3 MiB (14 %) at n = 10,000: the least
  squares builds a dense `(n + k) × k` design.
- F improves or stays the same in 16 of 18 cells. In the intercept design at
  n = 10,000, SLSQP and trust-constr end 4.8e-5 per unit weight above the
  linear start's point, below the 1e-4 distinct-objective threshold.
