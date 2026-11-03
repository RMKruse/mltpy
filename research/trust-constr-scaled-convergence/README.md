# trust-constr non-convergence on scaled exponential support rows

Evidence for [Locate trust-constr non-convergence on scaled exponential support rows](https://github.com/RMKruse/mltpy/issues/189), part of [Audit optimizer correctness, R parity, and performance](https://github.com/RMKruse/mltpy/issues/168). No production code was changed. The library source hash is `47fbb2b7…cebf`, identical to the audit baseline `2659daca`.

## Answer

**Confirmed cause.** The failure needs two things together:

1. **SciPy's merit penalty explodes because the start collides with the first monotonicity row.** With zero offset (or a constant negative offset after the support lift), the package start has θ_b[0] at the support floor and β = 0. That puts **every** support row exactly on its bound: g_i(θ₀) = 0. SciPy's interior-point method sets each slack to s₀ = max(−1.5·c, 1) = 1, so every row starts with a residual of about 1 (`tr_interior_point.py:325`).

   In the first barrier subproblem, the iterate raises θ_b[0] until it passes θ_b[1]. At the first SQP step whose ℓ2-merit penalty exceeds 1e6, the gap is θ_b[1] − θ_b[0] = −2e-7 to −5e-5, measured in all 67 failing calls. There h′ vanishes at the lower support end and the exact-NLL curvature becomes huge. The penalty rule ρ = max(ρ, q/((1−0.3)·vpred)) (`equality_constrained_sqp.py:149-152`) then sets ρ to 1e11–2e19. SciPy restarts each barrier subproblem from the initial penalty, but the rule re-inflates it at once.

2. **Curved rows turn that penalty into step rejection (a Maratos effect).** The scaled support rows g_i = θ_b[0]·exp(0.5·x_s,i·γ) + x_i·β + offset_i curve in (θ_b[0], γ). Every step therefore leaves a second-order linearisation error ‖b(z+Sd) − (A·d + b)‖, here 1e-9 to 3e-8. Multiplied by ρ ≈ 1e12, that error outweighs objective decreases of 1–300, so the actual merit reduction goes negative.

   About 96% of raw steps are rejected (e.g. 958 of 998). Second-order correction runs in about 93% of iterations (`equality_constrained_sqp.py:170-189`) but rescues only tiny steps. The trust radius stays near 1e-2, and the fit runs out of `maxiter = 1000` far from the optimum. For example, at n = 10,000 seed 0, trust-constr ends at LL −21058.93; auglag and the wide-gap start reach −10569.63.

**Specific to the nonlinear formulation?** Yes, for the stall. The linear-row control (same draw, no scaling term) takes the same collision and the same 3e12–2e13 penalty in all 9 calls. Its linearisation error is about 1e-15, so the penalty cancels in the reduction ratio, and all of those calls converge and pass the gates. The penalty explosion itself is generic to the start geometry; only curved rows make it fatal.

**Ruled out as causes (one-factor probes, seeds 0–2, n = 1,000):** dense versus sparse constraint Jacobians (identical failure), the analytic constraint Hessian term (zeroing it fails the same way), `initial_barrier_parameter = tol` (SciPy's default barrier fails the same way), x_s scale (0.3× and 3× fail), and perturbation restarts (all 36 R3 attempts fail with the same signature).

**Reporting.** On the exact-Hessian route the failure is reported truthfully (`converged=False`, status 0). On the BFGS route, which production uses for exponential interval data and which was probed here on exact data, trust-constr returns status 2. SciPy counts that `xtol` exit (trust radius below `xtol` once the barrier is small, `minimize_trustregion_constr.py:510-512, 565`) as success regardless of optimality. That gives **12 false successes** that the gates reject: 9 on scaled rows and 3 on the linear control. All 12 share the negative-gap penalty jump. On the linear control, though, rejected steps have no linearisation error, so the BFGS rejections are not explained by the Maratos mechanism alone. The production interval-route corpus record that fails (`features_32_s1`) stops on `gtol`, not `xtol`, so it is a different exit. No production false success on the `xtol` path is claimed.

## Evidence

### Corpus inventory

The audited corpora contain **no** exact-data scaled-exponential trust-constr design with nonlinear support rows above n = 150:

- **Nonlinear-row records:** `165_scaled` (R fixture, n = 150, shift + scale + offset: trust-constr ✓A in the solver audit, ✓I in the performance matrix). The interval designs `coverage_interval_*` (n = 150, offset ±0.2) and `features_32_s0-2` (n = 100, shift + scale) run on the BFGS route.
- **Linear rows despite scaling:** `161_*` and `163_*` (no shift, zero offset → θ_b[0] ≥ 0) and `features_31_*`.

The mandatory corpus's n = 10,000 exponential designs are unscaled. The failure is therefore new evidence, not a re-reading of existing records.

### Gated reproduction ([matrix.md](matrix.md), [summary.json](summary.json))

There are 21 cases. Scaled designs with zero offset run at n = 1,000, 2,000 and 10,000; constant +0.5, constant −0.5 and varying N(0, 0.3²) offsets run at n = 1,000; a linear-row control runs at n = 1,000. Every design uses dataset seeds 0–2, `MLT`-equivalent order 6, support [0, 1.01·max y], and draws X ~ N(0, I₂), x_s ~ N(0, 1), y ~ Exp(scale = exp(−0.3·x₁ + 0.3·x_s)). Seed 0 reproduces the [sparse probe](../trust-constr-sparse-probe/README.md)'s draw exactly: n = 10,000 trust-constr LL −21058.92637365 and n = 2,000 LL −3347.52037075, the same values.

Each case runs seven fits through `run_audit.fit` (90 s cap, every restart attempt gated), all re-gated at the case's common package-default anchor:

- trust-constr on the agreed CSR route (#185) at R0 and R3;
- production dense trust-constr at R0;
- trust-constr with BFGS in place of the exact Hessian;
- trust-constr from a diagnostic start whose θ_b spacing is widened ×6;
- auglag and SLSQP at R0 as comparators.

| Fit (21 cases each) | Accepted | Inconclusive | Rejected | Other |
|---|---:|---:|---:|---|
| trust-constr CSR R0 | 7 | 2 | 12 (all `converged=False`) | |
| trust-constr CSR R3 | 7 | 2 | 12 (all `converged=False`) | |
| trust-constr dense R0 | 6 | 2 | 7 | 3 timeouts (n = 2,000), 3 not run (n = 10,000) |
| trust-constr CSR + BFGS R0 | 4 | 1 | 16, **12 reported `converged=True`** | |
| trust-constr CSR, widened start R0 | **18** | 3 | **0** | |
| auglag R0 | 17 | 3 | 1 | |
| SLSQP R0 | 4 | 0 | 17 | mostly infeasible, as already recorded |

- **The 12 default-start rejections** are exactly the cases where every support row starts active: zero offset at every n, and constant negative offset. Rejected points lie 0.66–1.7 mean-NLL units above the best accepted point.
- **Positive and varying offsets** leave most rows strictly interior; there trust-constr is accepted or inconclusive. The one exception: on `scaled_varying_n1000_s0` the CSR fit reaches `gtol` only after 978 iterations (inconclusive), and the dense fit runs out of iterations (rejected).
- **Widened start:** it matches the best accepted point to within 7e-9 per observation in every case. At n = 10,000, seed 0, it finished in 1.4 s, against 13 s for the failing default (59 s with R3). Peak RSS stays ≤ 504 MiB per case process.

### Mechanism probes ([mechanism.json](mechanism.json), table in [matrix.md](matrix.md))

27 variants × seeds 0–2 at n = 1,000, each changing one factor of the production call. SciPy's SQP loop is instrumented in-process; [self_check.json](self_check.json) shows the returned θ is bit-identical with and without the instrumentation.

| Variant | Seeds 0/1/2 | Penalty jump at a negative gap |
|---|---|---|
| base (scaled, zero offset) | ✗R ✗R ✗R | 3/3 |
| linear rows | ✓A ✓A ✓A | 3/3 (harmless) |
| dense Jacobian / zero constraint Hessian / default barrier | ✗R in all 9 | 9/9 |
| BFGS | ✓R ✓R ✓R (false success) | 3/3 |
| lift θ_b by 1e-4, 1e-2, 0.3, 3 | ✗R in all 12 | 12/12 |
| lift θ_b by 1 | ✓A ✓A ✓A | 0/3 |
| widen θ_b spacing ×3 / ×6 / ×12 | 8 ✓A, 1 ✓I | 0/9 negative (two positive-gap jumps; both accepted) |
| ×6 with lift 3, BFGS, negative offset or varying offset | 11 ✓A, 1 ✓I | 0/12 |
| constant negative offset | ✗R ✗R ✗R | 3/3 |
| positive offset | ✓A ✓A ✓A | 0/3 |

A lift of 1 working while 0.3 and 3 fail shows that raising the start is not a reliable rule. What matters is whether the first barrier phase can close the slack residual without crossing the first monotonicity row. Widening the spacing gave that room in every probe. The empirical boundary has not been characterised beyond these designs.

## Remediation options this cause admits

None is selected here. None replaces an algorithm, changes the feasible set or adds a dependency.

1. **Start geometry for trust-constr support-row fits.** Start from a strictly feasible point whose monotonicity gaps leave room for the first barrier phase, e.g. widened θ_b spacing; also apply it to the restart perturbations. This is the only intervention that produced accepted points, and it did so on 18 of 21 gated cases (3 inconclusive, 0 rejected). It is a heuristic coupled to SciPy's slack initialisation and ℓ2-penalty rule. It changes iterates, not the problem, and could be keyed to the same trigger as #185 (observation-wise exponential support rows).
2. **Keep the status-quo route with truthful reporting.** This is the #185 contract for the scaled row: linear resources plus truthful `converged=False`. It is already true on the exact-Hessian route. It requires the agreed convergence contract ([Choose a scale-invariant convergence, feasibility and selection contract](https://github.com/RMKruse/mltpy/issues/179)) to reject `xtol`-type exits that fail independent first-order checks, which the BFGS false successes show is necessary.
3. **Document or refuse trust-constr for scaled support rows.** A documentation note, warning or `ValueError` steering users to the default auglag. This is an API-contract decision.

Ruled out from this evidence:
- Redundant-row removal or sparse/dense switching, because the representation is not the cause.
- Constraint-Hessian, barrier or BFGS changes alone; all were measured without effect.
- A linear reformulation of the support rows: none is equivalent with γ free (ADR 0005 Decision 2).
- Changing SciPy's penalty or slack rules, which belongs upstream, not in mltpy.

## Acceptance tests the remediation plan should carry

1. **Reporting (fast tier, needed by any option).** On `scaled_zero_n1000_s0` and `linear_zero_n1000_s0`, a trust-constr fit routed through BFGS, and any fit whose SciPy status is 2, reports `converged=True` only when the independent first-order gates accept the point. Today 12 of 12 such exits are false successes.
2. **Exact-route truthfulness (fast tier).** On `scaled_zero_n1000_s{0,1,2}` with today's start, trust-constr reports `converged=False` and is never selected over an accepted restart.
3. **Option 1 only (slow tier, 90 s cap, #185 RSS budgets).**
   - For the 21 cases in [summary.json](summary.json), trust-constr R0 and R3 on the CSR route return an independently accepted (or protocol-inconclusive) point within the best-known-quality comparison of the case's accepted auglag point.
   - No case is rejected.
   - The n = 10,000 cases finish within the cap and under 1 GiB.
   - Seeds 0–2.
4. **Option 1 non-regression.** Fits without support rows keep today's start bit for bit. Linear-row support fits either keep it, or pass the same gates under the new start.

## Rerun

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
.venv/bin/python research/trust-constr-scaled-convergence/run.py --self-check
.venv/bin/python research/trust-constr-scaled-convergence/run.py --all --jobs 6
.venv/bin/python research/trust-constr-scaled-convergence/mechanism.py
.venv/bin/python research/trust-constr-scaled-convergence/summarise.py
```

- [common.py](common.py): designs, the trust-constr route switch, and the recording-only SQP instrumentation.
- [run.py](run.py): the gated matrix; `results/` holds one JSON per case, with provenance, data hash, harness file hashes and every attempt.
- [mechanism.py](mechanism.py): the one-factor probes.

The evidence (`results/`, `mechanism.json`, `self_check.json`) was produced by the scripts at commit `2b3bff8`; each result records their SHA-256. The following commit only reformats them with ruff, and the self-check still passes after it. Gates and fit wrapper are reused unchanged from `research/solver-correctness-audit/` (`checker.py`, `run_audit.py`).

**Environment:** checkout `f14d80f`, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1 (scikit-sparse not installed), Accelerate BLAS, single-threaded env vars, Apple M5 Pro arm64, macOS 26.6.2.

**Limits:**
- Six case processes ran concurrently, so timings are indicative, not benchmarks.
- RSS is each process's own `ru_maxrss`, not the corpus's external monitor; memory is not the question here.
- The mechanism is established for order 6, two shift columns and one scale column. Other orders and dimensions are untested.
- The second-order status of active nonlinear rows is not assessed, as in the original audit.
