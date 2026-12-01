# trust-constr barrier and active-set polish: implementation evidence

Evidence for
[trust-constr barrier and active-set polish on support-row fits](https://github.com/RMKruse/mltpy/issues/238),
which implements [ADR 0012](../../docs/adr/0012-trust-constr-barrier-polish.md)
and records its amendment of Decision 2. The diagnosis behind the ADR is in
[`../trust-constr-support-polish/`](../trust-constr-support-polish/README.md).

Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS arm64. The code under test
is the #238 change on top of `697f08f`; `base` is `697f08f` itself.

## Polish first, SLSQP refinement as fallback

ADR 0012 first let the active-set polish *replace* the SLSQP refinement on
trust-constr fits with observation-wise exponential support rows. Its evidence
had at least 10,000 rows, and the refinement never runs above 1000 rows. On
smaller support-row fits the refinement did run. With it replaced, the suite's
#174 finding-5 case (`test_interaction_barrier_bias_case_is_reported_truthfully`)
fell 1.4e-9 (relative) below SLSQP's log-likelihood, where the test asks for
1e-10. Single-attempt interaction fits at n = 200 and 500 were rejected where
the refinement had recovered them.

The cause: trust-constr (BFGS, SciPy's default barrier) can stop on `xtol`
with every support row 1e-4 to 1e-3 off its boundary, with stationarity about 1.
No row is then within the polish's 1e-6 working-set distance. The local Newton
polish stalls on its line search or reaches its iteration cap, and a fresh SLSQP
solve still converges. On the #174 case the polish's working set is
inconsistent, as it is for auglag's polish there.

[`probe.py`](probe.py) compares four rules on the committed code, emulated by
wrapping `optimizer._polish_scipy_attempt` and `optimizer._scipy_polish`.
Run with `PYTHONPATH` on a checkout of `697f08f`, the same script measures
`base`. Results are in [`results.json`](results.json). Accepted counts are out
of 32 designs at n = 200 / 500 / 1000, using `accept` in
`tests/_solver_checker.py`.

| Rule | 1 attempt | default retries | #174 case: ll vs SLSQP (rel.) | #238 witness raises (8 seeds) |
|---|---|---|---|---|
| base | 32 / 32 / 12 | 32 / 32 / 23 | −2.6e-13 | 2, 3, 8 |
| replace | 29 / 25 / 27 | 32 / 31 / 32 | −1.4e-9 | 0, 0, 0 |
| **fallback (committed)** | **32 / 32 / 27** | **32 / 32 / 32** | **−2.6e-13** | **0, 0, 0** |
| then (refinement, then polish) | 32 / 32 / 27 | 32 / 32 / 32 | −2.6e-13 | 0, 0, 0 |
| large (refinement ≤ 1000 rows, polish above) | 32 / 32 / 27 | 32 / 32 / 32 | −2.6e-13 | 0, 0, 0 |

- **#238 witness.** These are the all-active exponential designs of the
  [issue comment](https://github.com/RMKruse/mltpy/issues/238#issuecomment-7283543973)
  (order 6, two normal covariates; unscaled with offset 0.2, scaled with
  offset 0.2, scaled with offset 0), at n = 1000 with default retries. The
  base raises "no finite, feasible candidate" on 2, 3 and 8 of the 8 seeds,
  because attempt 1 ends with status 4 at the old barrier. With the fixed
  barrier none raises. From one attempt at n = 50, 200 and 1000, every rule
  but the base matches auglag's log-likelihood within 1e-15 per observation;
  the base raises on all nine.
- The interaction designs are exponential, y-order 3 and 4 against a
  linear Bernstein x-basis, with offsets zero, ±0.3 and 0.4·(x − 0.5), and
  four data seeds. Which individual design a rule accepts changes with
  last-bit differences in the data (a scratch run that computed `0.9·(1/d)`
  instead of `0.9/d` accepted 19 of the base's n = 1000 designs instead of 12, not a superset).
  Only the counts carry weight.
- The fallback, then and large rules tie. The fallback was chosen with
  RMKruse as the smallest change to the decision. The polish stays primary on
  every usable attempt, whatever its raw status (Decision 3), and no small fit
  is worse than the refinement alone would leave it.

## The 36 frozen cells

[`replay.json`](replay.json) is `research/convex-kkt-certificate/replay.py`
run on the final code (one BLAS thread). All 36 frozen cells are accepted: each
is convex-certified, and the strict verdict is `inconclusive` on rank. Before,
22 were certified, 11 not certified and 3 raised. The re-measurement of the
resource tier and the cells belongs to
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210).

## Routes this change should not move

[`replay_routes.py`](replay_routes.py) fits 32 designs off the changed routes:
- every auglag route, including the refactored polish problem and candidate
  rule;
- SLSQP;
- trust-constr without observation-wise support rows.

It ran on `697f08f` and on the final code. All 12 auglag fits, all 12 SLSQP
fits and both interaction trust-constr fits (BFGS) are bitwise identical in θ,
log-likelihood, message and status. The six exact-Hessian trust-constr fits
move only through the barrier (Decision 1). θ moves by at most 4.8e-10 and
the log-likelihood by at most 2.8e-14, and all six stay verified.

## Reproduce

From the repository root:

```sh
env PYTHONPATH=src PYTHONWARNINGS=ignore \
  .venv/bin/python research/trust-constr-barrier-polish/probe.py \
  replace fallback then large
env PYTHONPATH=<checkout of 697f08f>/src PYTHONWARNINGS=ignore \
  .venv/bin/python research/trust-constr-barrier-polish/probe.py
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONWARNINGS=ignore .venv/bin/python \
  research/convex-kkt-certificate/replay.py \
  --output research/trust-constr-barrier-polish/replay.json
env PYTHONPATH=src .venv/bin/python \
  research/trust-constr-barrier-polish/replay_routes.py routes_new.json
```
