# Mandatory solver corpus completion

Evidence for [Complete the mandatory corpus for the solver audit](https://github.com/RMKruse/mltpy/issues/180), extending the [original solver audit](../solver-correctness-audit/README.md). No production code, defaults, tolerances, or algorithms were changed.

The original stopping, feasibility and reporting findings persist. The enlarged corpus adds two important findings: competing locally valid solutions on truncated problems, and a memory limit in trust-constr with observation-wise exponential support constraints. The earlier “no competing basins” observation applies only to the original corpus.

## Coverage and outcomes

All **302 designs** are accounted for. The final audit population has **6,234 records**: **5,477 returned fits**, **56 exceptions**, **36 memory-limit failures**, **two timeouts**, and **663 solver/start cells not run after no feasible draw in 100 construction attempts**. Initial aborted/repeated campaign work is preserved separately and is not counted as extra quality observations. The observed diagnostic campaign cost, including that work and worker startup/validation, is about **54.0 minutes**; this is not a performance comparison. The largest sampled process-tree RSS was **4.51 GiB**, an overshoot caught by the 4 GiB monitor.

Package-start policies (302 cases per row, including the intentional contract probes):

| Solver | Restart budget | ✓A | ✓R | ✓I | ✗A | ✗R | ✗I | Exception/resource |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| auglag | 0 | 133 | 68 | 24 | 0 | 66 | 8 | 3 |
| auglag | 3 | 137 | 69 | 24 | 0 | 60 | 8 | 4 |
| slsqp | 0 | 215 | 27 | 38 | 3 | 16 | 0 | 3 |
| slsqp | 3 | 216 | 27 | 38 | 2 | 16 | 0 | 3 |
| trust-constr | 0 | 142 | 22 | 125 | 0 | 1 | 3 | 9 |
| trust-constr | 3 | 142 | 23 | 127 | 0 | 0 | 1 | 9 |

✓/✗ is the raw success flag; A/R/I is independent accepted/rejected/inconclusive. The last column is retained in the denominator. These are fixed-corpus outcomes, not population failure-rate estimates.

The extension has 302 cases: 126 feature cases, 27 size/conditioning cases, 27 interaction cases, 114 cases filling cross-table pairs, six truncation contract probes, and two original interaction designs rerun with controlled starts. Every new non-contract design is repeated with dataset seeds 0, 1 and 2. These are deterministic diagnostic counts, not estimates of population reliability.

The [complete validity matrix](matrix.md) keeps raw status and independent validity separate. [Case accounting](coverage.md) records actual parameter counts, independent transformation-Jacobian singular values/condition estimates, feature levels, and feasible-start construction. The [machine-readable summary](summary.json) separates package policies, common starts and perturbations. Each case's [raw results](results/) retain returned parameters, warnings, attempt selection and normalized residuals. Actual arrays and constructed starts are in [data/](data/), with hashes in case metadata.

Coverage includes all six original shift links; exact, left, right and interval censoring; valid left/right/two-sided truncation; shift, scale-only and shift-plus-scale; zero/positive/negative/varying offsets; unit/nonuniform weights; n = 100/1,000/10,000; Bernstein orders 2/4/8; low/high applicable shift and interaction dimension; mild/heavy censoring; and adverse conditioning. The zero-weight/global-weight/pin/adversarial cases in the original audit remain prerequisite evidence, not newly rerun observations.

The initial three covering arrays are in [manifest.json](manifest.json). [Joint pair accounting](joint_pairs.json) fills their cross-table gaps, with an actual case witness for every feasible pair and reasons for excluded pairs. Shift severity is applicable to left/right censoring; high dimension denotes the shift design, while scale has one column. Interactions have their own valid exact-data factor space. Exponential scaling with interactions, censored interactions and fixed interaction parameters retain the original audit's rejection evidence. Broken scale/truncation combinations are separate contract probes rather than valid fitted-solution successes. Coverage is pairwise plus the mandatory targeted cases, not all higher-order combinations.

## New finding: competing local solutions under truncation

**Medium-high prioritization impact; confirmed numerical evidence.** On `features_27_s1`, an exact normal model with two-sided truncation on (0.01, 0.99), SLSQP and trust-constr candidates both pass the independent gates but have different objective values:

| Candidate | Independent mean NLL F | Independent reduced curvature |
|---|---:|---:|
| Better candidate, trust-constr | -0.335036629398 | positive |
| Worse candidate, SLSQP | -0.302663677609 | positive |

The gap is **0.03237295179 nats per observation**. Their conditional CDFs differ by **0.02834067** on the saved 101-point truncation-window grid. This is a distribution difference, not merely unidentified coefficient drift.

[basins.json](basins.json) retains the two points, independent complex-step scores, multiplier reconstructions, Hessian calibration, strict complementarity, full active-row rank and positive reduced independent Hessians. At these points the model is smooth and the constraints are linear. These checks support two competing constrained local minima at the audit tolerances; they are numerical evidence, not a global or exact-arithmetic existence proof. [basins.py](basins.py) regenerates the witness.

Other designs also have material spreads between locally accepted F values. Some have deliberately weak or near-flat directions, so those spreads alone are not all certified as distinct finite local minima. A small stationarity residual supplies no universal objective-gap bound. [summary.json](summary.json) retains the spreads without that stronger claim.

**Change to the original findings:** preserve the existing severity/confidence of stopping and reporting defects, but withdraw any extension of “no competing basins” beyond the original corpus. Local convergence and best-known quality must remain separate gates in performance comparisons. The existing fixed five-start protocol supplies evidence; a production initialization/multistart policy needs its own decision.

## New finding: dense trust-constr memory growth

**High operational impact; confirmed.** The large exponential shift and interaction designs supply one support inequality per observation. At n = 10,000, trust-constr crosses the 4 GiB process-tree RSS cap during optimization, before an independently checked point is available. Isolated trials distinguish this from validator memory use and retain other solvers' outcomes.

In pinned SciPy 1.18.1, `scipy/optimize/_trustregion_constr/tr_interior_point.py`, `BarrierSubproblem._compute_jacobian`, the dense branch constructs `np.diag(s)` and a dense block Jacobian over the inequality slacks. Its slack block alone has m² entries for m inequalities. At m = 10,000 that is approximately 800 MB in float64, before the other matrices and factorization workspace. Thus parameter count alone does not describe this path's memory cost. This is a source-backed explanation of the measured resource failure, not a general claim about every trust-constr model.

**Remediation implication:** decide whether the support-constraint route should use a sparse representation, equivalent redundancy reduction, or an explicit resource contract. No such change is made here, and replacing all solvers is not implied by this result.

## Existing findings and confidence

- **False successes and feasibility, confirmed:** raw success still occurs above the fixed stationarity/feasibility gates in the expanded unit-weight corpus. Keep the original convergence/reporting and feasibility findings. Conditioning and higher order do not make a raw success flag a validity certificate.
- **Restart selection, confirmed baseline:** retain the original counterexamples. New trials record each attempt and whether an accepted attempt was discarded. This extension does not replace that historical reproduction with aggregate counts.
- **Truncation/scaling/interaction evaluation, confirmed:** scaling with truncation raises raw dimension errors; interaction truncation can return a point for the untruncated likelihood. Those are the mathematics audit's known mechanisms, not new accepted models. Tail/clipping discrepancies remain explicit same-parameter rejections.
- **Laplace, inconclusive:** smooth KKT checks remain inapplicable at kinks. The separate Laplace decision remains open. A timeout or resource failure is recorded in addition to that mathematical limitation.
- **Profile inference, unchanged code-level confidence:** this extension does not exercise profile confidence-interval refits or upgrade that finding to a runtime reproduction.
- **Objective/weight scaling and translation, unchanged confirmed evidence:** the original analytical probes and weight sweep remain valid because the library source hash is unchanged. This extension does not claim to rerun them.

## Method, limits and calibration

The harness reuses `run_audit.py` and `checker.py` from the original audit and `oracle.py` from the mathematics audit. It rebuilds Bernstein/tensor values, likelihoods and interaction constraint rows independently. Truncation corrections and categorical/scaled interaction likelihoods are included. The original checker had stored same-parameter value discrepancies without rejecting them; this extension enforces the already agreed 1e-9 mean-NLL gate, including attempt checks. The original observer also followed each controlled start when choosing nonlinear row scales. [Shared-scale revalidation](shared_scale_checks.json) fixes them at the saved common anchor: none of the 108 affected final-point verdicts changes. These are enforcement of the protocol, not tolerance changes.

All gates remain in mean-weight objective units, with the original activity thresholds 1e-8/1e-7/1e-6 and shared-anchor constraint scales. Canonical coefficient coordinates use D = I in the saved fixture units, including the adverse-conditioning probes; scales are not chosen after seeing fitted results. The library gradient must agree with the independent likelihood differences. For analytic links, a complex-step check additionally calibrates the difference oracle. The exponential gradient uses the feasible-side branch formula, and Laplace remains explicitly nonsmooth. [self_check.json](self_check.json) records exact-rational basis error below 7e-16 and gradient calibration error below 3e-11 across the planned cases.

[local_quality.json](local_quality.json) adds independent exact-interaction Hessians, calibrated against differences of independent analytical gradients, and feasible directional probes. The checker uses a thin SVD for the right null space in this analysis, avoiding unused quadratic-size left singular vectors. This gives numerical local evidence, not global optimality. General second-order validation of active nonlinear rows and the rest of the mathematical corpus remain limited as in the original audit; the mathematics follow-up owns those claims.

Package policies use zero and three restarts with `random_state=0`. Every case also has a common independently checked feasible start. Nonlinear, degenerate, interaction and failure-prone paths get four perturbations from seed 172, at radii 0.1/0.1/1/1, at most 100 construction attempts each. After the basin finding, all initially regular truncation cases also receive these starts through the isolation runner. An unavailable feasible draw is a recorded `not run`, as allowed by the protocol; it is not an extra successful start. Large-order interaction cones often make the radius-1 draws unavailable.

Each optimizer fit has a 90-second cap and the external monitor samples process-tree RSS every 0.1 seconds against 4 GiB. Sampled peaks can overshoot a cap between polls; they are not exact OS high-water marks. A case worker originally lost later solver cells after being killed, so [recover_limits.py](recover_limits.py) reruns resource-affected trials individually. Aborted campaign data remain in `initial_campaign`; isolated records and monitors are in [recovery/](recovery/). This is the separately scoped correctness audit; the one-hour performance-campaign limit does not truncate it.

One initial large Laplace interaction fit overran its alarm because `_ncg_polish` catches `Exception` in its Hessian/optimization fallback. The audit deadline now derives from `BaseException`, with a real polish propagation self-check; affected trials are rerun in isolation with an external deadline. The late initial result is retained as historical overrun evidence, not credited as an in-budget fit. No library exception policy was changed.

## Provenance and rerun

The library SHA256 is `47fbb2b7f80fba6409455a9583b566b5947f7fd6176175c9b2a0c1cb1e27cebf`, identical to the pinned baseline `2659daca`. The first 188-case evidence/script revision is `f3a331d`; the cross-pair generator and basin witness are captured at `10e1f6a`. [Harness provenance](sources/README.md) preserves every intermediate source hash, including the checkpoint revision. Subsequent evidence commits contain deadline isolation; each case records its harness source hash. [environment.json](environment.json) pins Python/NumPy/SciPy/psutil, BLAS configuration, hardware, thread settings and reused-source hashes. The final committed directory is the immutable evidence handoff.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src
.venv/bin/python research/solver-mandatory-corpus/self_check.py
.venv/bin/python research/solver-mandatory-corpus/run.py
.venv/bin/python research/solver-mandatory-corpus/recover_limits.py
.venv/bin/python research/solver-mandatory-corpus/basins.py
.venv/bin/python research/solver-mandatory-corpus/recheck_scales.py
.venv/bin/python research/solver-mandatory-corpus/local_quality.py
.venv/bin/python research/solver-mandatory-corpus/summarise.py
.venv/bin/python research/solver-mandatory-corpus/verify.py
```

`complete_pairs.py` deterministically rebuilds `extra_cases.json` and `joint_pairs.json`. `run.py --case SUBSTRING` restricts fits. Existing completed results with a matching harness hash are reused; changed script revisions produce a separately recorded run. `recover_limits.py` resumes individual monitored trials.

No new R optimization, public end-to-end inference campaign, repeated performance measurement, or production test-suite run was performed. Timings here are diagnostic costs, not a speed ranking. The remaining mathematics audit and human contract decisions stay open. No unconstrained-global or population-reliability claim follows from this corpus.
