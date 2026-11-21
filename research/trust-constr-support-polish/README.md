# trust-constr on the frozen sparse-support cells: barrier and polish

Diagnosis for
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210).
At `69b5901`, trust-constr returns an accepted point on 22 of the 36 frozen
cells ([convex KKT replay](../convex-kkt-certificate/README.md)). This note
traces the other 14 to two causes and measures two interventions that, together,
certify all 36. **Diagnostic only: no production code, checker, threshold or
classification changed, and nothing here is sparse-support acceptance.** The
decision belongs to
[Should trust-constr get the active-set polish and an initial barrier independent of tol?](https://github.com/RMKruse/mltpy/issues/237).

Base `69b5901`. Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS arm64, one
BLAS thread. Source hashes are in [`results.json`](results.json).

## Cause 1: the shift barrier followed `tol` to 1e-12 (3 raising cells)

The shift path pairs trust-constr's exact Hessian with
`initial_barrier_parameter = config.tol` (#166, when `tol` was 1e-8). The
mean-weight acceptance fixes (`a7ef698`, #201) lowered the default `tol` to
1e-12, and the barrier fell with it. From start `perturbed_1_r0.1`, which is
strictly feasible (smallest row slack 0.25), trust-constr now ends with status 4,
"Constraint violation exceeds 'gtol'", after 118 iterations: θ₀ exceeds θ₁ by
0.053 and optimality is 3.4e7. Since `dbc4798` (#206) an infeasible point is no
usable candidate, so with `max_restarts=0` `optimize` raises. The same start and
data, refitted on earlier trees (raw trust-constr result, seed 0 cell):

| Tree | trust-constr status | Row violation | `optimize` |
|---|---|---:|---|
| `1c00943` (frozen draft merged) | 1, `gtol` | 0 | returns a feasible point |
| `f4198bf` (`a7ef698`) to `09ec7a7` | 4 | 5.3e-2 | returns the infeasible point |
| `dbc4798` to `69b5901` | 4 | 5.3e-2 | `RuntimeError` |

Replaying the captured call with one option changed isolates the barrier. SciPy's
default barrier 0.1 converges (`gtol`, optimality 2.6e-13), and so does the
pre-`a7ef698` combination `gtol = xtol = barrier = 1e-8`. Barrier 1e-8 with
`gtol = xtol = 1e-12` stops on `xtol` at optimality 4.9e-2, and `xtol = 1e-8`
alone does not help. SciPy's interior point starts every slack at
`max(−1.5·c(x₀), 1)` rather than at the row's value. It keeps the slacks
positive, not x feasible. With a negligible barrier nothing centres the slacks,
and the iterate leaves the region where F is defined.

No single barrier certifies all 21 shift cells (table below). Small barriers
lose feasibility from this start. From 1e-2 up, trust-constr stops on `gtol` at
barrier-biased points (stationarity about 0.81 at τ = 1e-8): SciPy's global
`gtol` test measures the Lagrangian gradient with the barrier multipliers
μ/sᵢ, not complementarity. That is the bias #166 guarded against.

## Cause 2: interaction trust-constr stops barrier-biased (11 cells)

Interaction trust-constr runs on BFGS with SciPy's default barrier, by decision
(#204). It stops on `xtol` with support rows just off their boundary:
stationarity at τ = 1e-8 from 1.0e-5 to 0.33. The rule planned for when
[P3](https://github.com/RMKruse/mltpy/issues/118) supplies an exact Hessian is
to pass `hess=` together with the small barrier. Injecting an exact Hessian
(central differences of the analytic gradient) makes **all 15 interaction cells
raise at every barrier tested, 1e-12 to 0.1**. The Newton iterates leave the
support, where F is undefined, and end with status 4.

## Measurements

`raw` is the point trust-constr returns. `polish` applies ADR 0008's
`active_set_polish` to it, with the objective, Hessian and rows the auglag path
passes (the interaction Hessian is today's finite-difference one), and scores
the polished point only when the polish converged. Counts are of `accept` in
`tests/_solver_checker.py` (strict verdict `accepted` or convex certificate
`certified`).

| Shift initial barrier | raw: accepted / not / raising | polish: accepted / not / raising |
|---|---|---|
| 1e-12 (today's `tol`) | 18 / 0 / 3 | 18 / 0 / 3 |
| 1e-10 | 18 / 0 / 3 | 18 / 0 / 3 |
| 1e-8 | 18 / 3 / 0 | 20 / 1 / 0 |
| 1e-6 | 20 / 1 / 0 | **21 / 0 / 0** |
| 1e-4 | 20 / 1 / 0 | **21 / 0 / 0** |
| 1e-2 | 15 / 6 / 0 | **21 / 0 / 0** |
| 1e-1 (SciPy default) | 3 / 18 / 0 | 20 / 1 / 0 |

| Interaction variant | accepted / not / raising |
|---|---|
| as shipped (BFGS, default barrier) | 4 / 11 / 0 |
| as shipped, then polish | **15 / 0 / 0** |
| exact Hessian, barrier 1e-12, 1e-8, 1e-4 or 1e-1 | 0 / 0 / 15 |

On the interaction cells the polish converges in 2 to 6 iterations, moves θ by
at most 1.4e-6 (max abs) and lowers F every time (by 6.5e-9 to 8.2e-7). The
cell with stationarity 0.33 needed a 1.2e-6 move: its barrier-biased rows lie
within the polish's 1e-6 working-set distance and are snapped onto their
boundary. All 15 polished points are convex-certified, with strict verdict
`inconclusive` (rank) as before.

## Suite at a fixed barrier

The full suite ran in scratch copies of `69b5901` with only the barrier line
changed to a constant and no polish (not committed):

- **1e-6:** 5,747 passed, 36 skipped, 16 failed. Every failure is a
  `test_constraint_routing` parametrisation asserting `barrier = tol`. No
  R-parity, weight-sweep, gate or #166 bias test changed.
- **1e-4:** the same 16 failures, plus
  `test_budget_one_records_a_single_start[trust-constr]`.

## Limits

- The polish ran after `optimize` returned. In production it would run inside
  each attempt and compete under the restart ranking (ADR 0008, Decision 3).
- The interaction polish uses the finite-difference Hessian, like auglag's
  interaction polish today; P3 would replace it.
- The polish was not measured on trust-constr fits without support rows.
- R has no trust-constr path, so there is no R reference for these options.

Run from the repository root (about seven minutes):

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONWARNINGS=ignore \
  .venv/bin/python research/trust-constr-support-polish/probe.py
```
