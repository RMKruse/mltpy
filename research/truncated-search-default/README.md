# Truncated search default: evidence (#209)

Evidence for [ADR 0007](../../docs/adr/0007-truncated-search-default.md). Run
every script from the repo root with `PYTHONPATH=src` and single-threaded BLAS
(`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). The cases come from
[`solver-mandatory-corpus`](../solver-mandatory-corpus/).

| Script | Question | Results |
|---|---|---|
| `witness_sweep.py package <solver> 100` | How often does a K = 5 search reach the witness's lower basin, and how often does each warning trigger fire? | `results/witness_package_*.json` |
| `corpus.py <before\|after> <solver> <out>` | Does the default regress any of the 62 truncated spread cases? | `results/before_*.json`, `results/after_*.json` |
| `compare.py` | Before/after misses, verification and regressions | `results/comparison.json` |
| `cost.py <out>` | Time and peak memory, K = 1 vs K = 5, n = 100 to 10,000 | `results/cost.json` |

"before" ran on an unmodified snapshot of `3a600e5` with
`OptimizerConfig(solver, random_state=0)`, which is K = 1. "after" ran on the
#209 implementation with default settings.

## Findings

- **Witness, 100 seeds, K = 5 around the package start.** trust-constr reaches
  F = −0.335036629398 on all 100 seeds and finds at least 2 distinct verified
  objectives on 99. SLSQP reaches it on 11 (only from radius-1 starts). auglag
  reaches it on 10 and raises on 28. The literal runner-up-gap trigger fires on
  18 trust-constr seeds; the adopted `distinct_verified_objectives ≥ 2` trigger
  fires on 99.
- **Corpus, 62 cases.** Misses fall from 19 to 10 (SLSQP), 15 to 9
  (trust-constr) and 35 to 28 (auglag). No case regresses to a worse verified
  objective, and none newly raises. With starts and retries on one shared RNG
  stream, auglag on `features_28_s0` lost the K = 1 retry that verified it.
  The spawned start stream removes that dependence.
- **Cost.** Time grows 1.7–8.3× and peak memory is unchanged.

The pre-implementation sweep, which also tried wider radii (49/100 and 56/100
hits for SLSQP), is on the ticket:
[100-seed sweep](https://github.com/RMKruse/mltpy/issues/209#issuecomment-6989898622).
Those numbers used the shared stream.

## #224: auglag's truncated failures and the start (2026-11-20)

[Should truncated fits default to trust-constr instead of auglag?](https://github.com/RMKruse/mltpy/issues/224)
was decided as follows: there is no solver switch and no fallback, because the
failures come from the package start (ADR 0007 amendment). The R comparison
used R 4.6.1, mlt 1.8.4 and alabama 2025.1.0.

| Script | Question | Results |
|---|---|---|
| `corpus.py after auglag <out>` at `faa6edf` | Did the active-set polish (ADR 0008) change auglag on the 62 cases? | `results/faa6edf_auglag.json` |
| `witness_sweep.py package auglag 100` at `faa6edf` | Did it change the witness? | `results/witness_package_auglag_faa6edf.json` (renamed from the script's output) |
| `witness_starts.py` | Why does auglag fail on the witness: its attempts, the outer cap or the start? | `results/witness_starts.json` |
| `export_case.py features_27_s1 <csv>`, then `Rscript r_witness.R <csv>` | What does R mlt do on the witness, from its own start and from mltpy's? | `results/features_27_s1.csv`, `results/r_witness.txt` |
| `rstart_corpus.py auglag,trust-constr,slsqp <out>` | The 62 cases from R's data-driven start (`mlt_start.py`, exact responses only) | `results/rstart.json` |
| `compare_rstart.py` | The package start against R's start | `results/rstart_comparison.json` |

- **After the polish.** auglag's misses fall from 28 to 20, accepted points rise
  from 37 to 45 and verified points from 35 to 43. It still raises on 5 cases
  (`features_38_*`, `features_14_s1`, `features_14_s2`). The witness is
  unchanged: 10 hits and 28 raises in 100 seeds.
- **Not the likelihood domain.** On the witness, every auglag attempt stops at
  the cap of 50 outer iterations, 4–7e-6 infeasible. The restart loop discards
  it as unusable, so no polish runs. With R's cap (`itmax = 1000`), the third
  K = 1 retry verifies the upper basin, −0.302664. At K = 5 the same cap cures
  none of the six raising cases.
- **The start.** mltpy's package start, `linspace(0, 1, 5)`, ignores the
  responses.
  - R's auglag from that start reports convergence at F = −0.2579, a nearly
    flat h.
  - R's default reaches −0.335037 from `.mlt_start`. That start is a
    least-squares fit to `F⁻¹(ECDF) − offset` under the monotone rows, and the
    port reproduces it to 12 digits.
  - From R's start, all three mltpy solvers verify −0.335037 in one attempt;
    auglag needs 18 outer iterations.
  - R's own point stops at `eps = 1e-7`, about 1e-7 infeasible, so the oracle
    rejects it at the 1e-8 primal gate. Its F agrees to 1e-9.
- **Corpus from R's start.** A miss is measured against the best accepted F
  over every recorded run, including these. The bar is therefore lower than in
  ADR 0007, and the package-start counts here are higher than its table.

  | Solver (K = 5) | Misses | Accepted | Verified | Raises | Time (s) |
  |---|---|---|---|---|---|
  | auglag | 27 → 2 | 45 → 61 | 43 → 57 | 5 → 0 | 97 → 60 |
  | SLSQP | 22 → 2 | 59 → 61 | 56 → 57 | 0 → 0 | 7 → 4 |
  | trust-constr | 22 → 12 | 53 → 51 | 54 → 54 | 6 → 5 | 22 → 16 |

  At K = 1, auglag's misses fall from 38 to 2 and its raises from 12 to 0. That
  K = 1 baseline is the `3a600e5` "before" run, made before the polish.
  *(Corrected in #234: the R-start "K = 1" runs were K = 5, because
  `search_budget="auto"` resolves to 5 on a truncated fit even with an explicit
  seed; all 186 `k1` records in `rstart.json` equal their `k5` records. The
  port's weighted ECDF also missed R's normaliser, so the 14 weighted cases did
  not start from R's start. See the "#234" section for the re-measurement.)*
  R's start is not better everywhere:
  - on `features_29_s0`, every solver settles at −0.3102 from it, while
    auglag and trust-constr reach −0.3249 from the package start;
  - at K = 5, auglag newly misses `joint_shift_01_s2`, and trust-constr newly
    misses `joint_shift_01_s0`, `joint_shift_01_s1` and `joint_shift_01_s2`.

  Keeping both starts, simulated as the better recorded run per case, gives 2
  misses each for auglag and SLSQP and 11 for trust-constr.
- **Different failures.** From the package start, trust-constr raises on six
  cases (`features_09_s0`, `joint_shift_06_s0` to `s2`, `joint_shift_11_s0`
  and `s1`). auglag fits four of them, so a trust-constr default would add
  raises. From R's start, trust-constr is the weakest of the three solvers.

## #234: the package start of truncated fits (2026-11-23)

Evidence for
[Should the package start be R's data-driven .mlt_start?](https://github.com/RMKruse/mltpy/issues/234)
and [ADR 0013](../../docs/adr/0013-truncated-data-driven-start.md). Every run
is on `f337eb0` (auglag polishes each attempt, ADR 0008), with R 4.6.1 and
mlt 1.8.4. Results are in `results/234/`.

| Script | Question | Results |
|---|---|---|
| `corpus.py before <solver> <out>` | The 62 cases from the linear (package) start at K = 1 | `linear_k1_*.json` |
| `corpus.py after <solver> <out>` | The same at the default K = 5 | `linear_k5_*.json` |
| `rstart_corpus.py <solver> <out>` | The same from the data-driven start (corrected ECDF), K = 1 and K = 5 | `datadriven_*.json` |
| `compare_234.py` | Misses, acceptance, raises and time per start and K | `comparison.json` |
| `witness_starts.py results/234/witness_starts.json` | The witness from both starts | `witness_starts.json` |
| `untruncated_corpus.py <solver> <out>` | Do untruncated fits care about the start? | `untruncated_*.json` |
| `parity_designs.py`, `Rscript r_start_parity.R`, `start_parity.py` | Does the port's solve reproduce R's `.mlt_start`? | `parity_designs.csv`, `parity_r_starts.json` |

Two errors in the #224 evidence are corrected here:

- **K = 1 was K = 5.** Since `0dcab8d`, `search_budget="auto"` resolves to 5
  on a truncated fit even with an explicit seed. `OptimizerConfig(solver,
  random_state=0)` therefore ran K = 5. Both scripts now pass `search_budget=1`.
- **The weighted ECDF.** R's `.wecdf` divides by the sum of the per-value weight
  sums, so the largest response gets exactly 1 and its infinite base quantile
  drops the row. The port divided by `w.sum()`, which numpy sums in another
  order. That gave 1 − 3e-16, a huge finite quantile that dominated the least
  squares on the 14 weighted cases. With the fix, the port's solve (BVLS in
  increments) matches R's quadprog start to ≤ 1.5e-11 on four designs. They
  cover weights with a zero weight, offsets, ties, covariates and four links.

Findings:

- **Corpus.** A miss is a point that is not independently accepted, or more
  than 0.01 above the best accepted F over every recorded run.

  | Solver | Linear K = 1 | Data-driven K = 1 | Linear K = 5 | Data-driven K = 5 |
  |---|---|---|---|---|
  | auglag: misses / raises / time (s) | 34 / 4 / 32 | 1 / 0 / 19 | 26 / 0 / 95 | 1 / 0 / 60 |
  | SLSQP | 32 / 0 / 4 | 1 / 0 / 2 | 22 / 0 / 7 | 3 / 0 / 4 |
  | trust-constr | 28 / 6 / 12 | 12 / 7 / 7 | 22 / 6 / 26 | 12 / 5 / 17 |

  From the data-driven start, auglag accepts all 62 cases. Its one miss,
  `features_29_s0`, is the case where every solver settles 0.0147 worse from
  the data-driven start. The linear start alone reaches the better basin there
  for auglag and trust-constr.
- **K = 5 around the data-driven start adds nothing measurable.** SLSQP's two
  extra K = 5 misses (`joint_shift_06_s1`, `s2`) are the same F, which the
  oracle grades inconclusive instead of accepted. For trust-constr, K = 5 turns
  the two `features_09` raises into accepted, unverified points.
- **Both starts in one set.** Picking per case the better of the data-driven
  and linear K = 1 runs leaves 0 misses for auglag, 1 for SLSQP and 10 for
  trust-constr. This is a simulation, not a measured search.
- **trust-constr.** Its 7 raises from the data-driven start are all exponential
  designs with covariates (100 or 1,000 support rows). Six also raise from the
  linear start. Two misses (`joint_shift_01_s1`, `joint_shift_09_s1`) are lower
  F than from the linear start, but graded inconclusive. These failures belong
  to the trust-constr support-row work (ADR 0012), not to the start.
- **Support rows.** On all 17 exponential cases, the lift onto the support rows
  leaves exactly one support row active.
- **Witness.** From the linear start, auglag and SLSQP verify the shallow basin
  −0.302664 and trust-constr the lower one, −0.335037. From the data-driven
  start, all three solvers verify −0.335037 in one attempt (auglag in 18 outer
  iterations).
- **Untruncated fits.** Only 9 untruncated corpus cases are exact, unscaled and
  not interaction fits. The others are 98 interaction, 63 scaled and 51
  censored. On all 9, both starts give the same F within 3e-13 on every solver,
  as convexity predicts.
