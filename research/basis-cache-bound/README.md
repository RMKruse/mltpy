# Acceptance measurement for the byte-bounded Bernstein cache (#219)

The acceptance gate of [Bound Bernstein basis caches by retained
bytes](https://github.com/RMKruse/mltpy/issues/219), specified on the map
[Bound the Bernstein basis caches by retained bytes](https://github.com/RMKruse/mltpy/issues/287).
It compares the parent commit (`d962053`) with the branch. Full tables are in
[`tables.md`](tables.md).

## Reproduce

```sh
git archive d962053 src | tar -x -C "$TMP/base"
PY=/path/to/.venv/bin/python BASE_SRC="$TMP/base/src" sh research/basis-cache-bound/run_all.sh
python research/basis-cache-bound/summarize.py
```

`run_all.sh` runs one process per (revision, workload). It interleaves the two
revisions per workload, alternating which goes first, so load drift hits
both. It is resumable; delete `results/` for a clean run. A clean run takes
about 14 minutes.

## Method

- **Workloads:** the 23 of [`research/basis-cache-fitting`](../basis-cache-fitting/README.md)
  (same data, seeds and configs), plus `mlt_exact_o20_3e5`: exact, plain
  `mlt`, order 20, n = 3×10⁵. That one's training design is
  8·n·(2k+3) = 98.4 MiB, above the 64 MiB budget; none of the 23 exceeds
  32.81 MiB.
- **Timing:** one warm-up run is discarded, then 5 timed runs, each starting
  from a cleared global cache (cold, as in #289), with `random_state=0`. The
  median is reported. "Warm" means the process and its imports are warm; each
  fit still builds its design once, on both revisions. On the profile workloads the time is fit plus
  `confint(type="profile")`.
- **Fingerprints:** θ, the log-likelihood and the profile CI bounds, as float
  hex, compared across all six runs of both revisions.
- **Retained payload:** content-key bytes plus array bytes, with arrays
  deduplicated by base buffer (the parent's raw `B` is its assembled `B`).
  Read after every fit and confint.
- **Prediction:** 32 changing 10⁵-row `density` batches at orders 6 and 20
  (the 561.52 MiB and 1586.91 MiB cells of #288), then a repeated
  550,000-row grid at order 6. 64 MiB holds a single group of up to 559k rows
  at order 6.
- **Environment:** recorded in every JSON (`env`, with per-run load); see
  `tables.md`.

## Result

**The gate passes** (measured 2026-12-12, branch on top of `d962053`, load
1.2–3.3 and not controlled):

- **Time:** every workload is within 5% of the parent. The worst ratio is
  1.030 (`ia_bs4x2_1e3`, 27 ms against 26 ms, with a branch spread of 9.3%)
  and the best 0.950. The 98.4 MiB design (`mlt_exact_o20_3e5`) runs at 1.006,
  7.85 s against 7.81 s. The design is held whole for the call and nothing
  thrashes.
- **Bit-identity:** θ, the log-likelihood and the profile CI bounds are
  bitwise equal to the parent in all 24 workloads and all six runs of each
  revision.
- **Nothing left behind:** every branch fit and confint leaves 0 bytes in the
  global cache. The parent left between 0.18 and 148.77 MiB per fit.
- **Prediction retention:** 32 changing 10⁵-row batches leave 57.22 MiB in
  5 entries at order 6 (parent: 561.52 MiB) and 32.81 MiB in 1 entry at
  order 20 (parent: 1586.91 MiB).
- **Repeated grid:** a 550,000-row grid at order 6 stays resident (62.94 MiB),
  and repeat calls take a median 5 ms against 89 ms for the first.

The fitting cost accepted in the decisions (one rebuild per post-fit `score()`
on the training data, one per profile `confint`) is inside these numbers for
the profile workloads, which time fit plus confint: 1.006 and 1.003.
