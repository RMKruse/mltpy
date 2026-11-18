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
