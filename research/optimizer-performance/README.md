# Optimizer performance at independently verified accuracy

Evidence for [Compare optimizer performance at independently verified accuracy](https://github.com/RMKruse/mltpy/issues/175), on [Audit optimizer correctness, R parity, and performance](https://github.com/RMKruse/mltpy/issues/168). This is a research branch: no production code, default, tolerance or dependency changes, no PR and no merge.

## Answer

**Reliability and resource limits dominate the remediation decision. There is no general solver-speed winner at the required quality.** All 98 selected designs and 2,860 planned cells are accounted for: 4,240 records comprise 3,912 returned fits, 42 memory-limit outcomes, 37 exceptions/preparation failures and 249 unavailable feasible perturbations. No final fit timed out. Repetitions and intentional contract probes remain visible, with historical replaced observations preserved separately.

On the 92 intended-fit designs, excluding the six truncation contract probes, the package default-start/default-retry route gives:

| Solver | Accepted | Rejected | Inconclusive | Memory limit | Raw success / rejected point | Raw success / inconclusive point | Restart attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| auglag | 38 | 37 | 17 | 0 | 23 | 17 | 42 |
| SLSQP | 63 | 20 | 9 | 0 | 11 | 9 | 27 |
| trust-constr | 33 | 13 | 40 | 6 | 12 | 39 | 8 |

These are fixed-corpus counts, not population success estimates. Inconclusive checks are distinct from demonstrated rejection. Raw success is retained separately throughout [the full matrix](matrix.md).

The clean repeated R comparison is the exact normal-link benchmark at a common start and equivalent constraints. The explicit R route used a median **22.0 ms** solver call, versus **7.52 ms** for Python auglag and **9.91 ms** for trust-constr. All ten paired observations pass the independent point, objective and direct distribution gates. R/Python median solver-time ratios are **2.92** and **2.22**; including independent checks, they become **1.25** [descriptive paired 95% interval 1.23–1.27] and **1.20** [1.19–1.21]. These compare the declared installed stacks and reference settings, with the thread-control limitation below.

SLSQP's roughly **1.83 ms** call on that benchmark is excluded from the R speed comparison: its finite log-density difference is about **3.8e-5**, above the agreed `1e-6` gate, despite a nearly identical objective and a passing first-order check. Native R public fits and the exponential scale benchmark do not supply a complete accepted repeated comparator. [Direct pair tables](comparisons.md) retain every exclusion and its count; [timing tables](timings.md) retain all observed costs.

## Ranked bottlenecks and smallest next interventions

| Rank | Measured cost and confidence | Smallest next intervention to evaluate |
|---|---|---|
| 1. Dense support-row trust-constr path | At n=10,000, 42 selected cells hit the 4 GiB process-tree cap after **33.5–71.6 s**, without an accepted point. The largest sampled RSS was **4.52 GiB**, an overshoot between polls. Confirmed across shift/interaction designs and seeds; the quadratic slack-matrix mechanism is established in the mandatory solver audit. | Resolve the existing [trust-constr resource contract](https://github.com/RMKruse/mltpy/issues/185): test an equivalent sparse/reduced representation or an explicit resource rejection. Preserve feasible sets and validation gates. |
| 2. Unverified stopping and restart selection | Zero-retry versus default-retry accepted counts are **38→38**, **64→63**, **33→33**. On `160_offset_-0.5`, SLSQP's package cost grows **2.03→8.62 ms** over three retries and replaces an accepted point with one failing stationarity at **1.50e-6**. Confirmed numerical observation; larger budgets alone show no net acceptance gain here. | Implement the already agreed [verification and selection contract](https://github.com/RMKruse/mltpy/issues/179), then remeasure this fixed corpus. |
| 3. Interaction inference work | On the n=1,000, ten-parameter tensor case, accepted SLSQP calls take **1.33 ms** in the optimizer and **4.36 ms** in public fitting. A complete ten-parameter FD Hessian requires **220 scalar likelihood calls**. The six-parameter auglag diagnostic builds two Hessians, requiring **168 FD scalar calls**. Extra counter runs verify these counts; diagnostic timings are separate from headline repetitions. | Reuse the existing independently checked analytic interaction-Hessian route, retaining action/curvature gates and inference semantics. The prior mathematics audit's adversarial accuracy finding remains open. |
| Audit cost, separately | The large 37-parameter tensor case spends about **27 ms** in SLSQP optimization, **356 ms** in public fitting and **10.8 s** in the first independent validator; supplemental checks increase time to acceptance further. This is measured audit work, primarily full row checks and curvature validation. | Keep audit validation cost separate when evaluating application latency. Production convergence checks remain the first-order contract already decided; this exhaustive audit is not a proposed per-fit implementation. |

No additional public Hessian-action failure occurred among the **389 checked public observations**, including repetitions, that reached that gate. Other observations failed earlier gates or remained inconclusive. This restricted result does not overturn the mathematics audit's known interaction-Hessian counterexample. The literal logistic control also retains its public-Hessian exception and the original censoring-flag interpretation; the corrected regression report remains the relevant historical correction.

The slowest independently accepted public fit in the first coverage pass took **0.712 s**. Audit validation can push time to acceptance above **16 s** on the large tensor cases. These costs have separate columns and meanings.

The existing initialization/multistart, likelihood-domain, Laplace, mathematics-corpus and remediation-priority tickets retain their scope. The measurements introduce no replacement solver or changed default. They support correctness/resource remediation before another performance campaign.

## Measurement populations

- **Prepared:** one backend call on prepared package arrays/closures, at the saved common feasible start; zero internal restarts and no wrapper polish. The package's finite invalid-trial treatment and backend settings remain intact. Preparation is outside its timer.
- **Optimizer, zero retries:** package `optimize()` with its default start, zero restarts and normal polish.
- **Optimizer, default retries:** package `optimize()` with its default start, three restarts and normal polish. Restarts stop according to the unchanged package policy.
- **Public fit:** a fresh basis and model from in-memory response/covariate arrays, package defaults above, eager Hessian/score computation and result snapshots. This is not CSV parsing or process/import startup.
- **Independent validation:** exercised separately, included in time to acceptance. Rejected/inconclusive fits have no finite time to accepted solution. Backend status remains separate.

The selected panel has 98 designs. It retains all 17 nominated-regression designs (literal and corrected censoring included), all 27 size/conditioning cases and all 27 interaction cases across seeds 0/1/2, the original shift-link/censoring controls and interaction designs, three two-sided-truncation basin cases, six intentional truncation contract probes, and six large exponential support-row cases. It reuses the [mandatory solver corpus](../solver-mandatory-corpus/README.md) and [original solver audit](../solver-correctness-audit/README.md). The rest of the 302-design correctness corpus is prerequisite evidence rather than a repeated performance population. Six contract probes are tabulated separately from reliability on intended fits.

One complete coverage pass precedes repetitions. Eleven declared Python designs target three cold processes and ten warm repetitions after a warmup; warm cells are interleaved by solver/population in seed-172 rounds in one case process, with fresh coefficients/model instances. Three R designs have repeated explicit/public routes. Other selected designs have a single first-pass observation and support no timing-precision claim. The five controlled starts cover the selected nonlinear, interaction, ill-conditioned, regression and truncation cases; unavailable feasible perturbations remain explicit non-runs. The standalone memory and counter runs never enter headline timing distributions.

## Validity and comparison

The [agreed acceptance protocol](https://github.com/RMKruse/mltpy/issues/172#issuecomment-6563332662) governs unchanged gates and canonical scales. Independent Bernstein/tensor polynomials, unclipped row probabilities, constraint reconstruction, calibrated scores, multiplier reconstruction at three activity thresholds, complementarity and rank checks are reused from the correctness/mathematics audits. A library singleton evaluation for every observation additionally enforces the weighted mean absolute row-error gate, preventing cancellation in the total NLL. Laplace and active nonlinear support curvature remain inconclusive where their applicable analysis is missing.

`quality.py` derives a second curvature route independently: density/CDF endpoint derivatives composed with the transformation Jacobian and its second derivatives, including the truncation denominator. It calibrates the complex-score Hessian action before a point enters comparisons. Unscaled exponential support rows have constant Jacobians, even though the prerequisite checker represents them as a callable; they receive a linear-support check. The original-domain exact exponential argument is checked explicitly. Public fits must also pass the eager observed-information Hessian action gate: a valid coefficient estimate and a valid inference result are different observations.

An admitted timing pair must pass independent acceptance and lie within the mean-NLL gate of the best independently valid value found for that case. CDF/survival and finite log-density parity are checked **directly between the two compared points**; inconsistent zero/infinite density behavior excludes a ratio. Differences from the best point's entire distribution are a separate diagnostic, particularly in weakly identified directions. The grid has 101 support values plus observed and truncation endpoints. Regression-sized cases use all training rows; larger cases use the saved deterministic 100-row sample plus covariate/scale/offset extrema. This is exercised-grid/local numerical evidence, without a global-optimality claim.

## R routes

`reference.R` uses the installed `mlt` likelihood and score. Raw `ctm` shift columns have the same sign here as Python. Tensor columns are explicitly permuted from R's y-fast layout to Python's row-major layout, with same-parameter row values/scores checked before output comparisons.

The initial R harness omitted an explicit RNG seed. `continuation_history.json` preserves those observations, refreshed Python cells and the interrupted trial outside the final reliability/ratio populations. The separately bounded continuation reruns every R cell with seed 172 and refreshes the three Python comparison designs in the same campaign. Solver settings and acceptance thresholds are unchanged. `reference_seeded.R` is generated by `replay_r.py` from the pinned original script, adding the seed and timers for native R validation work. Those timers enter time to acceptance; the solver timer still excludes them.

- **Explicit prepared reference:** native R likelihood/score with independently reconstructed Python-equivalent monotonicity and exponential lower-support constraints, solved by `alabama`. Its documented tightened reference budget is in `settings.json`; it is not R's default optimizer policy. The timed call excludes native model/setup work.
- **Native public fit:** fresh `ctm`/`mlt()` with installed defaults, including the normal fallback and post-fit behavior. Exponential native fits solve a different feasible set and never enter matched-problem speed ratios. Public R and Python differ in eager inference work, so public-fit comparisons are user-visible workflow costs, not isolated algorithm ratios.

R subprocess total execution is retained alongside the fit timer; isolated R import timing is unavailable. R `proc.time()` elapsed measurements have millisecond granularity; very short R observations merit no precise speedup headline. Missing native counters remain unavailable rather than zero.

## Limits and provenance

Library SHA256 `47fbb2b7f80fba6409455a9583b566b5947f7fd6176175c9b2a0c1cb1e27cebf` matches baseline `2659daca`. The fitting harness/data checkpoint is `763d860`. Final evidence pins source/data hashes, starts, actual settings and machine/package versions. No package upgrades were made.

The initial campaign and its extension share one one-hour clock. They reached the extension's 57-minute measurement cutoff before completing the extra starts. After the user requested continuation on 2026-11-03, a separately logged continuation received its own one-hour cap and preserved the original clock, results and interrupted trial. `continuation_manifest.json` records the remaining trials and refreshed comparison cells; `continuation_state.json` preserves the new deadline across restarts. Workers run sequentially. Both windows include startup, warmups, validation and memory work.

Every fit has a 90-second wall cap; process-tree RSS is sampled every 0.1 seconds against 4 GiB. Polling can overshoot. Resource failures are additional outcomes, not mathematical rejections. Peak memory is absolute sampled process-tree RSS; isolated memory runs also retain the Python OS high-water mark and post-import baseline. R process-tree memory includes the Python validation/controller worker, and per-process peaks distinguish that overhead.

All five thread environment variables are fixed at 1 before startup. `runtime_threads.json` records that macOS denied per-thread inspection; its zero activity count means unavailable evidence, not zero running threads. The actual pool size remains unverified. NumPy reports Accelerate; R loads its own libRblas with Fortran dependencies (`r_blas_linkage.json`). R/Python comparisons describe these installed stacks, without a thread-normalized or isolated-algorithm speed claim. Hardware, power settings and background load are recorded. Repetitions describe timing variability on this machine, not independent estimates of population solver reliability.

## Assets and reproduction

- `manifest.json`, `extension_manifest.json`, `continuation_manifest.json`, `settings.json`, `default_starts.json`: selected designs, execution order, solver settings, default-start reconstruction and policy scope. Native R starts are dry initializations with an identity optimizer, never fitted/accepted outcomes.
- `data/*.npz` and metadata: actual input arrays/starts and their hashes; selected R inputs also have JSON exports.
- `records.json`, `monitors.json`: every fit/non-run, warning/status, point, validator, timing and external resource record. Worker errors include their logs. `runs/` is ignored transient work, consolidated into these artifacts.
- `matrix.md`, `timings.md`, `comparisons.md`, `summary.json`: full denominators, cold/warm distributions, accepted-only costs, direct pair exclusions, bootstrap summaries, multistart service costs and memory. A best-point distribution match in `timings.md` is distinct from direct paired parity.
- `self_check.json`, `provenance_check.json`, `verification.json`: harness checks, source/data reconstruction and final accounting. Unchanged point validations and their measured costs are reused by source hash when only comparison/reporting code changes.
- `counter_check.py` / `counter_check.json`: six extra diagnostic runs measuring FD scalar calls through the actual likelihood entry point; excluded from timing/reliability populations.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
.venv/bin/python research/optimizer-performance/self_check.py
.venv/bin/python research/optimizer-performance/campaign.py --export
.venv/bin/python research/optimizer-performance/campaign.py
.venv/bin/python research/optimizer-performance/extend_starts.py
.venv/bin/python research/optimizer-performance/continue_campaign.py
```

`extend_starts.py` shares the first phase's clock and preserves unfinished work when the cap is reached. `continue_campaign.py` finishes the pending work, records the seeded reference rebaseline and runs `finalize.py`, `self_check.py` and `summarize.py`. Resuming an existing continuation preserves its deadline. Source/data provenance and the actual measurement populations are explicit; the continuation never changes the historical initial timings in place without archiving them.

Use a fresh evidence directory/checkout for a rerun: the harness overwrites its own run files. macOS requires permission for process-tree monitoring. The final evidence commit is the immutable handoff. No production test-suite run or replacement-solver experiment is part of this ticket.
