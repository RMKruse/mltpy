# How fitting depends on the Bernstein caches (#289)

Evidence for [Measure how fitting depends on the Bernstein
caches](https://github.com/RMKruse/mltpy/issues/289), on the map [Bound the
Bernstein basis caches by retained bytes](https://github.com/RMKruse/mltpy/issues/287).
Measured at `e9c1281` with no library changes. Full tables: [`tables.md`](tables.md)
(A traffic, B time per policy, C spread, D memory, E eviction, F minimum sizes).

## Reproduce

```sh
PY=/path/to/.venv/bin/python sh research/basis-cache-fitting/run_all.sh
```

A clean run takes about 1 h 30 min: fit timing, memory and eviction about
70 min, the bisection about 20 min. The script is resumable, so delete `results/` for a clean run.
Modes run one per process: `fit`, `memory`, `evict`, `asmset`, `minsize`.

- **Environment:** Apple arm64, 15 CPUs, 24 GiB, macOS 26.6.2, Python 3.13.13,
  NumPy 2.5.4, SciPy 1.18.1. Load average was 1–3 and not controlled. Every
  JSON records its revision, versions and per-run load.
- **Method:** the two module caches are replaced by `OrderedDict` subclasses
  that one controller drives. The policies are:
  - `current`: the library's own behaviour.
  - `native`: the library's real dicts, as a control for harness overhead.
  - `bypass`: every lookup misses.
  - `budget:<MiB>`: a byte LRU over both caches with the entry caps lifted.
    Keys are counted, shared `B` is counted once, and an entry larger than
    the budget is refused.
  - `thresh:<MiB>`: the entry caps are kept, and an entry above the threshold
    is refused.
  - `local`: the caches are unbounded inside the scope of a public call
    (`fit`, `confint`), dropped when it returns, and missed outside it. This
    is the prototype of fit-local holding.
- **Timing:** each fit starts with the caches cleared. Every policy gets a
  discarded warm-up, then 5 reps whose policy order rotates each rep. The
  tables give medians, and every run is kept in the JSON.
- **Skip rule:** on a cell whose warm-up pass took more than 60 s, a policy
  whose hits and misses equal `current`'s or `bypass`'s builds the same
  bases. It is run once and bit-checked, and the table shows the matching
  policy's median, marked `=cur` or `=byp`. This applies to 5 cells:
  - the order-20 fit at n = 10⁵;
  - the interval and Survreg fits at n = 10⁵;
  - both profile cells.

  On the three n = 10⁵ cells `local` was inferred this way, not timed. The
  profile cells timed it, because its `confint` misses once per group.
- **Workloads,** order 6 unless stated:
  - BoxCox, exact, n = 10³ / 10⁴ / 10⁵;
  - MLT order 20, exact, n = 10⁴ / 10⁵;
  - Coxph and Survreg (Weibull, log y), right-censored, n = 10³ / 10⁴ / 10⁵;
  - BoxCox with 30% interval-censored rows, n = 10³ / 10⁴ / 10⁵;
  - MLT, left-censored, n = 10³ / 10⁴;
  - Coxph, left-truncated and right-censored, n = 10³, with the K = 5 search;
  - BoxCox with weights and offset, n = 10⁴;
  - BoxCox with scaling, n = 10⁴;
  - interaction Bs4⊗Bs2, n = 10³ / 10⁴;
  - profile `confint()` on BoxCox and Coxph, n = 10³.

  The truncated cell at n = 10⁴ was dropped for run time.

## Findings

### 1. What a fit uses (table A)

- **One assembled entry per distinct response vector, then hits.** A fit
  misses once per group and then hits on every likelihood evaluation:
  - 300–3,600 hits on most fits;
  - 96,720 on the truncated K = 5 search;
  - 179k and 471k in the profile `confint()`, which misses nothing because
    the fit's entries are still resident.

  The groups are the exact rows, the censored bounds (an interval row gives
  two, one per bound), the truncation bounds, and for interaction fits the
  y-basis, the x-basis and a 1-row support group. That makes 1–3 distinct
  keys per cache. The censored paths slice `y` into fresh arrays on every
  call, but content keying maps them to the same 1–3 keys.
- **The raw cache is never hit during a fit,** in all 23 cells. Its entries
  (`B` and the one-use `B_low`) are build intermediates.
- **Fit working set:** the assembled entries alone, Σ 8·n_g·(2k+3) bytes over
  the groups:
  - 120 B per group row at order 6 (11.44 MiB at n = 10⁵);
  - 344 B per group row at order 20 (32.81 MiB at n = 10⁵).

  `asmset.json` confirms this byte for byte.
- **Interaction fits** hit only 4 times, because they build the Kronecker
  design once (#147).

### 2. Cost of losing the cache inside a fit (table B, `bypass`)

| path | bypass / current |
|---|---|
| exact, order 6 (BoxCox, weights + offset, scaled) | 4.1–6.8× |
| right- / left- / interval-censored, order 6 | 2.4–5.1× |
| truncated, K = 5 search | 3.6× |
| exact, order 20 | **27–33×** (1.9 s → 64 s at n = 10⁵) |
| profile `confint()` | 3.0–4.1× (22.5 s → 69 s for Coxph) |
| interaction Bs4⊗Bs2 | 1.01–1.12× |

θ, NLL and the profile CIs are bit-identical under every policy in every
cell.

### 3. Budgets and thresholds (tables B and F)

- **Below the working set, a byte LRU thrashes; it does not degrade.**
  - On two-group fits the large group is refused, and its one-use raw
    entries evict the small group. Coxph and Survreg at n = 10⁵ with
    4 MiB: 0 hits, 1,527 / 5,448 raw insert-evict cycles, the full bypass
    cost.
  - The interval fit at n = 10⁵ costs the full bypass under 16 MiB,
    although each of its groups is below 16 MiB.
- **A threshold keeps whatever groups fit.** Under the same 4 MiB threshold
  those cells cost 1.7–2.3× instead of 3.1–4.2×.
- **Minimum to reproduce `current`'s work,** by bisection to 0.25 MiB, each
  checked one step below:
  - **Threshold:** the largest single assembled entry, rounded up.
  - **Budget:** the whole assembled set for one-group fits. Multi-group fits
    at n = 10⁵ need 18–26% more (Coxph 13.5 vs 11.44 MiB; interval 18.75 vs 14.87 MiB),
    because the raw build transient of the last group evicts an older
    assembled entry under LRU.
- **Smallest values that keep every measured workload within 5%:**
  - 33 MiB budget, or 33 MiB threshold;
  - both are set by the order-20 exact fit at n = 10⁵ and its single
    32.81 MiB entry;
  - of the candidates, **64 MiB** passes (worst 1.03, within noise) and
    16 MiB fails:
    - order-20 exact at 10⁵: 33×;
    - interval at 10⁵: 3.1×;
    - BoxCox at 10⁵ under the 4 MiB budget and the 4 MiB threshold: 6.8×.
- **No fixed bound suffices without fit-local holding.** The requirement is
  linear in n. A 64 MiB budget covers about 5.6 × 10⁵ exact rows at order 6
  and about 1.9 × 10⁵ at order 20, a little fewer for multi-group fits.
  Past that, a fit pays the bypass cost: 2.4–33× on the measured paths.

### 4. Fit-local holding (`local`, tables B and D)

- **Time:** 0.98–1.03 × `current` on the 20 timed cells. Run-to-run spread
  is up to 17% on the smallest cells (table C), so this is noise.
- **Profile `confint()`:** it runs in a scope of its own and rebuilds each
  group once, at 0.99–1.00 ×. A model that kept the design would not rebuild
  it at all.
- **Memory:**
  - The traced peak equals `current`'s (36 MiB for BoxCox at 10⁵, 84 MiB
    for order 20 at 10⁵).
  - The cache peak equals the fit's working set.
  - **0 bytes remain after the call;** `current` keeps the working set.
- **Bypass memory:** at n ≥ 10⁴ its traced peak is 16–39% lower, because no
  entry is held.

### 5. Fit entries lost to a prediction burst (table E)

- **The caps evict every fit key.** Under the entry caps, 32 changing-batch
  `predict(density)` calls at m = n evict all of the fit's keys and leave
  56 MiB at 10⁴ and 561.5 MiB at 10⁵.
- **Losing them later costs little:**
  - `score()` on the training data: one basis build, +14.5 ms at n = 10⁵
    and +1.8 ms at 10⁴;
  - a refit: one miss per group, +4–36 ms at n = 10⁵, at most 1.5%.
- **What does matter** is keeping the design inside one optimisation and
  across the roughly 130 refits of a profile `confint()`.

## Harness checks

- **Overhead:** `native` / `current` = 0.98–1.01.
- **Behaviour under `current`:** equal to the library's. Traffic counts and
  fingerprints were recorded under `current`, which keeps the library's caps
  and LRU order.
- **Budget accounting:** keys plus base buffers, deduplicated across both
  caches by reference count, as in #288.
- **One harness fix, not in the data:** the first run aborted at the interval
  cell, because the workload was built without `censoring=INTERVAL`. The
  cell was fixed and the run resumed. No completed cell was rerun.
