# auglag polishes each attempt before the restart stop test (#228)

Before/after evidence for
[auglag polishes each attempt before the restart stop test](https://github.com/RMKruse/mltpy/issues/228),
decided in question 4 of
[Which test ends the restart loop, and what happens when no attempt is usable?](https://github.com/RMKruse/mltpy/issues/217).
"Before" is `de56abe` (local `v0.6.0`); "after" is that commit with the change.
Measured on 2026-11-22 with Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1 and
single-threaded BLAS, on macOS (Darwin 25.6.0).

## The change

The ADR 0008 active-set polish moved from once after restart selection into
each auglag attempt, on every route (shift, interaction, the
increment-coordinate scaled-support path, pins, profile refits). Each
attempt's candidate is its raw auglag point or its accepted polish, under ADR
0008's unchanged rule. The failure-retry stop test, the restart ranking,
`CompetingSolutionsWarning` and the search records judge that candidate.
Budgets, gate thresholds, the polish method and the ranking are unchanged.

Two consequences of the new scope needed a rule each, both from the existing
ranking:

- A raw point the gate cannot score (its NLL raises) ranks as unusable, as
  `_restart_loop` ranks it, so a usable converged polish replaces it. Before,
  `_accept_auglag_polish` kept the raw point when scoring it raised; that path
  was unreachable while only the selected, usable point was polished.
- A nonfinite raw θ gives the polish no start and is not polished.

## Files

| File | What it does |
|---|---|
| `suite_probe.py` | pytest plugin: logs every `_optimize` call: attempts, selected attempt, failure retries, polishes (converged, accepted, time), verdict, θ, search records |
| `compare.py` | Matches the before and after logs on `(test, call index)`; two runs per tree separate run-to-run variation (hypothesis data, fresh `random_state="auto"` seeds) from real changes |
| `cost.py` | Wall time, three repetitions after a warm-up, of the ADR 0007 truncated cost designs, the witness and an n = 10,000 exponential shift fit |
| `witness_k1.py` | Traces each auglag attempt on the witness (K = 1, or the budget given): raw point, polish, candidate |
| `cost_table.py` | Tabulates the two `cost.py` outputs (the table under Cost) |
| `results/suite_comparison.json` | `compare.py` output: totals, class transitions, every changed selected point |
| `results/cost_before.json`, `results/cost_after.json` | `cost.py` output |

Commands (from the repo root; `PYTHONPATH` names the tree under test):

```bash
MLTPY_PROBE_LOG=before1.jsonl PYTHONPATH=<tree>/src:research/auglag-per-attempt-polish \
    pytest <tree>/tests --rootdir=<tree> -p suite_probe -q   # twice per tree
python research/auglag-per-attempt-polish/compare.py before1.jsonl before2.jsonl \
    after1.jsonl after2.jsonl results/suite_comparison.json
PYTHONPATH=<tree>/src python research/auglag-per-attempt-polish/cost.py results/cost_<label>.json
PYTHONPATH=src python research/auglag-per-attempt-polish/witness_k1.py [K]
```

## Suite

Both runs of each tree pass: 5,763 tests before and 5,774 after (the 11 new
tests), with 36 skipped. Totals over the 2,636 auglag fits present in both
trees:

| | before | after |
|---|---|---|
| Polishes: converged / accepted | 2,387: 2,377 / 2,174 | 2,767: 2,737 / 2,483 |
| Polish time, whole suite | 2.50 s | 3.21 s |
| auglag attempts | 2,876 | 2,854 |
| Failure retries (fits with any) | 259 (94) | 236 (84) |
| Verified / unverified / no usable candidate | 2,348 / 98 / 3 | 2,350 / 97 / 2 |
| auglag fit time, whole suite | 51.5 s | 51.2 s |

Every attempt is now polished, so there are 380 more polishes. They cost
0.7 s over the suite and are paid back by the retries they end.

**Gate classes.** 59 fits vary from run to run within one tree and are left
out of the matched comparison. Of the other 2,577 auglag fits, 2,306 stay
verified, 80 stay unverified and 2 keep raising. Two fits improve and none
gets worse or newly raises; 187 intended-error fits raise the same error.

- The ADR 0007 witness at K = 1 (`features_27_s1`) raised "no finite,
  feasible candidate". Attempt 1's raw point violates monotonicity rows by
  6.4e-6, with F = −0.687, below every feasible value. Its polish restores the
  three violated rows, settles after 8 iterations and verifies the shallow
  basin, F = −0.3026636776, the point SLSQP reaches from the package start. No
  failure retry runs.
- The witness at its K = 5 default returned an unverified point after three
  retries: F = −0.3018620761 with max |θ| = 309. Now starts 1, 2 and 5 verify
  the shallow basin (equal to 1e-12 relative), start 3 is unusable and start 4
  unverified, and no retry runs (`witness_k1.py 5`). Starts 1, 2 and 5 are
  infeasible raw points whose polishes settle in 7–8 iterations. Start 4 is
  the usable flat-valley point of ADR 0008's Consequences: its polish stops at
  the 30-iteration limit and offers nothing, as before. Start 3's polish
  raises one of the errors ADR 0008 decision 6 catches, so its raw point
  stays unusable. auglag
  still misses the lower basin, F = −0.3350366294, which trust-constr
  reaches.

**Selected points.** 62 matched fits return a different θ; every one is
listed in `results/suite_comparison.json`.

- The two witness fits above.
- 60 fits reach the same point through a different attempt or start: the
  largest change is 2.3e-9 in θ (|θ| ≈ 25,
  `test_large_offset[25.0-auglag]`), far inside `rtol=1e-6, atol=1e-10`. The
  largest log-likelihood change is 4.8e-7 on a weight-sweep fit with weights
  near 1e8 (1e-15 relative). In 37 of them all three retries still run
  because every candidate is inconclusive (rank-deficient exponential
  support); they now pick a different, equally good polished attempt.

**R parity** holds at unchanged tolerances: all six cases of
`tests/test_optimizer_start_sensitivity.py` from all 11 starts, the β-pinned
`test_fixed_beta_at_optimum_reproduces_fit` at `rtol=1e-6`, and exact pins
(`test_fixed_params_pin_holds_exactly`).

**The scaled Coxph default fit** (`reference/scaling_coxph_*`,
`random_state=0`) is verified at attempt 1 with no failure retry. Before, it
ran all three retries and polished attempt 3. Both return the same θ to within
2e-15 and the same log-likelihood, −184.19616713373057.

## Cost

`cost.py`, default `OptimizerConfig` (auglag, polish on, K = 5 on the
truncated designs, K = 1 on the exponential fit), each case in a fresh
single-threaded process, three timed fits after a warm-up. `witness` is
`features_27_s1`, the same design as `truncated_intercept_100`, built by the
corpus code. The n = 10,000 exponential shift fit follows the sparse-support
design family: seed 0, `X ~ N(0, I₂)`, `y ~ Exp(exp(−0.3·x₁ + 0.2·x₂))`, order
6, support `(0, 1.01·max y)`.

| case | time before → after (median of 3, s) | verdict | F | failure retries | polishes (time) | max abs Δθ |
|---|---|---|---|---|---|---|
| truncated_intercept_100 | 1.36 → 0.95 (-30%) | rejected → verified | -0.3018620608 → -0.3026636776 | 3 → 0 | 1 (0.04 s) → 5 (0.06 s) | 3.1e+02 |
| truncated_intercept_1000 | 3.42 → 3.68 (+8%) | rejected | -0.3233668922 | 3 | 1 (0.08 s) → 8 (0.34 s) | 0.0e+00 |
| truncated_intercept_10000 | 11.31 → 11.86 (+5%) | verified | -0.3439794081 | 0 | 1 (0.02 s) → 5 (0.57 s) | 0.0e+00 |
| truncated_shift_100 | 1.34 → 1.02 (-24%) | raises → verified | - → -0.3517557121 | - → 0 | - → 5 (0.07 s) | - |
| truncated_shift_1000 | 7.00 → 8.46 (+21%) | rejected | -0.3467770611 | 3 | 1 (0.09 s) → 8 (1.07 s) | 0.0e+00 |
| truncated_shift_10000 | 11.20 → 11.48 (+2%) | verified | -0.3807799278 | 0 | 1 (0.03 s) → 5 (0.14 s) | 7.8e-14 |
| witness | 1.50 → 1.01 (-33%) | rejected → verified | -0.3018620608 → -0.3026636776 | 3 → 0 | 1 (0.04 s) → 5 (0.06 s) | 3.1e+02 |
| exponential_shift_10000 | 4.19 → 4.66 (+11%) | inconclusive | 1.0477102502 | 3 | 1 (0.01 s) → 4 (0.05 s) | 7.1e-14 |

- **Faster where the polish now ends the retries** (−24% to −33%): the
  witness design, and `truncated_shift_100`, which raised before. It now
  verifies F = −0.3517557121, the basin SLSQP verifies from the package start
  (F = −0.3517557121 in `truncated-search-default/results/cost.json`); the
  design has lower basins (trust-constr K = 5: −0.3992), as ADR 0007 records.
- **Slower where every candidate stays unverified** (+8%, +21%): all three
  retries still run, and each of the 8 attempts is now polished. On
  `truncated_shift_1000` the polishes take 1.07 s instead of 0.09 s; each
  attempt also scores its raw point and its polish against the gate.
- **2–5% slower on verified n = 10,000 designs**: every start is polished,
  not only the selected one (0.57 s of polish on `truncated_intercept_10000`).
- **The exponential shift fit** (n = 10,000, inconclusive before and after,
  so all three retries run) pays 0.04 s more polish. Its median difference is
  within the spread of the repetitions (4.13–4.82 s before, 4.24–4.76 s
  after).

No case gets a worse verdict or newly raises. The selected point changes only
where the verdict improves.
