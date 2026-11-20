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
  K = 1 baseline is the `3a600e5` "before" run, made before the polish. R's
  start is not better everywhere:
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
