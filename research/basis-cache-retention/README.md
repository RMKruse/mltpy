# Bernstein cache retention and reuse on prediction paths (#288)

Evidence for [Measure what the Bernstein caches retain and serve on prediction
paths](https://github.com/RMKruse/mltpy/issues/288), on the map [Bound the
Bernstein basis caches by retained bytes](https://github.com/RMKruse/mltpy/issues/287).
Measured at `a8e093a`, with no library changes. The harness swaps the two module
caches for `OrderedDict` subclasses that count hits, misses, inserts and
evictions. Keys, values and LRU order are unchanged, and every hit/miss pair
tested returns bitwise-identical output.

## Reproduce

```sh
PY=/path/to/.venv/bin/python sh research/basis-cache-retention/run_all.sh   # ~1 min
```

- `harness.py inserts | retention | hits` runs one mode per process and writes
  `results/*.json`.
- `summarize.py` builds `tables.md`: table A (inserts), B (retention) and
  C (hit vs miss).
- **Environment:** Apple arm64, 15 CPUs, 24 GiB, macOS 26.6.2, Python 3.13.13,
  NumPy 2.5.4, SciPy 1.18.1. Each JSON records its git revision, versions, load
  average and cache caps.
- **Models:** fitted on n = 1000 with `random_state=0`. These are the BoxCox,
  scaled BoxCox, Colr, Lm, MLT right-censored, Coxph, Lehmann, Survreg
  (LogBernstein), Bs4⊗Bs2 interaction, scaled Bs3⊗Bs1 interaction and Polr
  designs of #140, at order 6 unless stated.
- **Payload:** key bytes plus array bytes, with arrays deduplicated by base
  buffer across both caches. RSS is reported separately and is not the bound.

## Findings

### 1. What one cache miss costs in bytes

An assembled-cache miss on n rows at degree k ≥ 1 stores:

| held by | array | bytes |
|---|---|---|
| raw and assembled (same object) | `B`, n × (k+1) | 8n(k+1) |
| raw only | `B_low`, n × k (degree k−1, for `dB` / `derivative()`) | 8nk |
| assembled only | `dB`, n × (k+1) | 8n(k+1) |
| keys | two raw keys on `t`, one assembled key on `y` | 3 · 8n |

That totals **8n(3k + 5) bytes**: 184 B per row at order 6 (17.55 MiB at
n = 10⁵) and 520 B per row at order 20 (49.6 MiB). Keys are 13% of the
payload at order 6 and 4.6% at order 20. The shared `B` is 30% (order 6),
so counting it twice would overstate the payload by that much. The measured
first-call payloads match the formula exactly (table B, k = 1, minus the
fit's 0.175 MiB).

An interaction call misses twice, once for the y-basis on m rows and once for
the x-basis on m rows (Bs4⊗Bs2: 8m·17 + 8m·11 = 224 B per row). A censored
`score` splits its rows into an exact group and a censored group, so it also
inserts two groups, which together cover the rows once.

### 2. Which public calls insert (table A)

| call | inserts |
|---|---|
| `predict` with `what` ∈ {trafo, distribution, survivor, density, hazard}, all shift paths (BoxCox, scaled, Colr, Lm, MLT, Coxph, Lehmann, Survreg) | 1 group on the m response rows |
| the same on interaction models (incl. scaled) | 2 groups: y-basis and x-basis, m rows each |
| `predict(what="quantile")` and `simulate`, shift and R-style paths | **nothing** |
| the same on Survreg | one 50-row grid group (9 KiB), reused on every call |
| the same on interaction models | the x-basis on m rows, plus two 1-row y-basis groups at the support ends (reused); bisection midpoints are uncached (#146) |
| `score(y, X)` exact | 1 group on y |
| `score` right-censored (MLT, Coxph, Lehmann, Survreg) | 2 groups (exact rows, censored rows) |
| `residuals(type="score")` | the training design (the fit's own groups) |
| `residuals("cox-snell" / "deviance")` | 1 group on the evaluation points |
| `confband` | 1 group on the grid |
| Polr (`fit`, `predict_proba`, `predict_class`) | nothing (`OrdinalBasis`) |

The raw cache is hit on prediction only through `derivative()`. The shift
`density` / `hazard` / `confband` paths call `basis.derivative()` after
`evaluate()`, and that call hits the raw `B_low`. On every path, an identical
repeat call hits the assembled cache.

On shift paths the fit inserts its training design once and then hits it
about 300–1500 times (assembled hits during `fit`, table A). Interaction fits
hit it only 4 times, because they build their Kronecker design once per fit
(#147). Ticket #289 measures that dependence.

### 3. Retention under changing batches (table B)

Payload grows linearly with the number of calls k until the **entry caps**
stop it:

- **Shift paths, single group per call:** the caps stop growth at **k = 32**,
  where the raw cap of 64 = 2 × 32 and the assembled cap is 32. The payload
  there is 32 × 8m(3k+5).
- **Interaction paths and censored `score`:** two groups per call, so growth
  stops at **k = 16**.

| path | order | m = 10³ | m = 10⁴ | m = 10⁵ |
|---|---|---|---|---|
| BoxCox `distribution` / `density`, `confband`, Survreg | 6 | 5.62 MiB | 56.15 MiB | **561.52 MiB** |
| BoxCox `distribution` / `density` | 20 | 15.87 MiB | 158.69 MiB | **1586.91 MiB** |
| interaction Bs4⊗Bs2 `distribution` / `density` | 4 × 2 | 3.42 MiB | 34.18 MiB | 341.80 MiB |
| Coxph `score` on new censored data | 6 | 2.81 MiB | 28.08 MiB | 280.76 MiB |

- **#219's cell reproduces exactly at HEAD:** 32 × 100,000 at order 6 holds
  561.52 MiB, all of it prediction entries.
- #146 removed only the interaction quantile retention. Every
  value-and-derivative prediction path still retains up to the caps.
- At order 20 and m = 10⁵ the payload reaches 1.55 GiB. Process RSS rose
  642 → 2258 MiB over that cell.
- **The fit's own entries are evicted** by call 32 on shift paths and by
  call 16 on interaction paths and censored `score`, whatever m is: plain
  LRU by entry count. Survival does not depend on size.

### 4. Value of hits (table C)

- **Saved time on a hit:** on every cached path the saving is the basis
  build, about **0.14 µs per row at order 6** (14 ms at m = 10⁵, 1.5 ms at
  10⁴, 0.2 ms at 10³) and **0.39 µs per row at order 20** (39 ms at m = 10⁵).
- **As a ratio,** a hit is 4–6× faster than a forced miss for
  `predict` (distribution, density, hazard), 2× for `confband` and 10–16× for
  `score`.
- **A varying `X` with a fixed `y` grid** keeps the full saving on shift
  paths, because only `y` is cached. On interaction paths the y-basis still
  hits but the x-basis misses and inserts every call. The saving falls to
  about 60% (9.5 of 15.8 ms at m = 10⁵), and each call leaves a one-use
  x-basis group behind.
- **Shift `quantile` and `simulate`** use no cache: hit and miss times are
  equal (240 ms at m = 10⁵).
- **Hit/miss correctness:** every cell returns bitwise-identical output on a
  hit and a miss.

### 5. What a byte budget would evict, per workload

These follow from the sizes above under a byte-budgeted LRU, with shared
arrays counted once and key bytes included:

- **Changing batches** (new `y` every call: `predict`, `confband`, `score` on
  new data). Every entry is used once. The budget holds the most recent
  ⌊budget / 8m(3k+5)⌋ groups and evicts the oldest first; nothing in this
  workload loses a hit. The fit's training design becomes the LRU-oldest
  entry after the first prediction call. It goes as soon as new payload
  exceeds the budget less the fit's own payload (0.175 MiB at n = 1000), for
  example on the first m = 10⁵ order-6 call under any budget below 17.7 MiB.
  Today it survives 31 calls of any size on shift paths, and 15 on
  interaction paths.
- **Repeated grid, same `y`** (with the same or a varying `X` on shift paths).
  The working set is one group: 17.55 MiB at m = 10⁵ and order 6, 49.6 MiB at
  order 20. A budget at least that large keeps every hit, so each call stays
  hot and nothing useful is evicted. A budget smaller than one group, or a
  size threshold below it, loses the 14 ms (order 6) or 39 ms (order 20) per
  call at m = 10⁵.
- **Interaction, same `y` grid, varying `X`.** The y-group is refreshed by
  every hit. The one-use x-basis groups age out first, so the budget evicts
  exactly the entries that never hit, provided it fits one y-group plus one
  x-group (21.4 MiB at m = 10⁵ for Bs4⊗Bs2).
- **Survreg and interaction quantile end-points, Polr.** These are tiny
  (≤ 9 KiB) or absent, and are reused on every call; any budget keeps them
  as long as they stay recent.
- **Raw-only `B_low`** (8nk bytes, 26% of a group at order 6). It hits on
  prediction only on the derivative paths (`density`, `hazard`, `confband`
  after `evaluate`). Under a shared byte budget it is the first evictable
  piece that a hot assembled entry does not protect.

## Defects found while measuring (outside this ticket)

- **Survreg residuals:** `Survreg.residuals(type="score")` raises a bare
  `AssertionError` (`model.py:2664`, `assert isinstance(self.basis,
  BernsteinBasis)`), because the Survreg basis is `LogBernsteinBasis`.
  CLAUDE.md forbids a bare `assert` in library code.
- **Polr score:** `Polr.score(y, X)` on the training labels raises
  `ValueError: OrdinalBasis cut positions must be in [1, 4], got min=0`.
  Polr does not override `score`, so the raw labels reach `OrdinalBasis`
  without encoding.

Table A records both errors. Neither touches the caches.
