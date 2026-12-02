# Sparse support-row resource tier

The slow resource tier of
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210),
under the
[resource contract](https://github.com/RMKruse/mltpy/issues/185#issuecomment-6616292601).
It runs each fit in an isolated worker and samples the worker's RSS from
outside. Each returned point is judged by `accept` in `tests/_solver_checker.py`:
the strict verdict, the convex KKT certificate (ADR 0009) and the MFCQ
certificate (ADR 0011).

## Reproduce

From the repository root, with the dev environment active (about three
minutes):

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONWARNINGS=ignore python research/sparse-support-acceptance/run.py
```

The harness reads the historical corpus and saved starts without modifying them.
It replays all 36 memory-limit cells, each in a separate worker, followed by the
scaled n = 10,000 and shift n = 100,000 probes from the original sparse
investigation. The parent samples worker RSS with `ps` every 50 ms and kills a
worker that exceeds its memory budget or 90 s of wall time, startup and
checking included. Workers spawn no subprocesses. On macOS the monitor needs
permission to inspect processes. The growth probe is not checked for quality,
because its criterion is memory only.

The exit status checks:

- every worker completes within its budget: 1 GiB (2 GiB for the growth probe)
  and 90 s;
- all 36 cells return a point that `accept` accepts;
- the scaled probe does not report `converged=True` on a point `accept`
  rejects.

[`results.json`](results.json) records every returned point, its three
verdicts, sampled peak RSS, wall time, the source hashes, the environment and
the corpus data hashes. The worker log (`results.worker.log`) is scratch
output.

## Evidence

Measured at `19f04f9` (ADR 0012's barrier and active-set polish included),
with Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS arm64 and one BLAS thread.

| Workload | Max sampled RSS | Max worker wall time | Criterion | Result |
|---|---:|---:|---|---|
| 21 shift cells, n = 10,000 | 157.1 MiB | 1.91 s | < 1 GiB, < 90 s, accepted | 21 accepted |
| 15 interaction cells, n = 10,000 | 169.5 MiB | 8.84 s | < 1 GiB, < 90 s, accepted | 15 accepted |
| Scaled probe, n = 10,000 | 173.5 MiB | 10.82 s | < 1 GiB, < 90 s, truthful status | `converged=False`, MFCQ-certified |
| Shift growth probe, n = 100,000 | 777.1 MiB | 86.46 s | < 2 GiB | pass |

These are sampled RSS values, not an allocator-level peak.

**The 36 cells.** Every cell's strict verdict is `inconclusive`, on the rank of
its active Jacobian alone. Every cell is convex-certified and MFCQ-certified,
with t* = 0.333 on the shift cells and 0.200 on the interaction cells.
Stationarity is at most 1.4e-11 at every activity threshold, primal violation
at most 2.2e-16, and complementarity at most 1.1e-17. The library's NLL and
gradient agree with the independent oracle to 2.8e-16 and 8.9e-16. Twenty
shift cells stop on `gtol` and one on `xtol`; 11 interaction cells stop on
`xtol` and 4 on `gtol`. The active-set polish converges on all 36.

**Library status.** All 36 cells and the scaled probe report
`converged=False`. The library gate calls each point `inconclusive` on rank,
because MFCQ in the library gate (ADR 0015) is not implemented yet:
[Library gate verifies rank-deficient fits under MFCQ](https://github.com/RMKruse/mltpy/issues/247).
The flag never claims a point the checker rejects, so the status is truthful.
Because no attempt verifies, every failure retry runs. On cells run with
`max_restarts=3` this costs up to 3.6 times the single-attempt time (interaction:
8.4 s against 2.4 s), and every retry returns the same point.

**Scaled probe.** trust-constr stops on `gtol` after 271 iterations. The polish
moves θ by 1.7e-8, with all 10,001 support rows in its working set. The point
is out of the convex class (scaled, nonlinear rows) and MFCQ-certified at
t* = 0.101, with stationarity 4.4e-16. In the first measurement at `6f87ab5`
it reported a raw success at stationarity 7.0e-6, inconclusive on rank.

**Growth probe.** Memory is well inside its budget. Its wall time went from
15.7 s at `6f87ab5` to 86.5 s, close to the harness's 90 s kill. The probe has
no time budget in the contract. Timing the same fit in one process
(`max_restarts=0` against the default 3) attributes the growth:

- one attempt takes 24.7 s, almost all inside trust-constr (225 iterations,
  stopping on `xtol`). The active-set polish takes 0.09 s and the gate 0.03 s;
- with the default three failure retries, the fit takes 88.7 s: four attempts,
  all returning the same log-likelihood, because the gate calls each one
  `inconclusive` on rank.

Once #247 verifies the first attempt, the retries stop and the probe should
take about 25 s.

## History

- **`6f87ab5` (CSR draft, `106cb8c`).** All budgets passed: at most 153.7 MiB
  and 2.46 s on the 36 cells, 150.6 MiB and 6.04 s on the scaled probe,
  649.1 MiB and 15.72 s on the growth probe. No cell was accepted: 18 were
  rejected and 18 were inconclusive on rank. That run judged points with the
  strict checker only.
- **`69b5901`** (`research/convex-kkt-certificate/`): 22 cells certified,
  11 not certified and 3 raising.
- **`19f04f9`** (this record): all 36 accepted.

The diagnosis between the last two is in
[`../trust-constr-support-polish/`](../trust-constr-support-polish/README.md)
and the fix in [`../trust-constr-barrier-polish/`](../trust-constr-barrier-polish/README.md).

## Fast tier

`tests/test_optimizer_sparse_support.py` holds the fast routing and
equivalence tests. They cover the solver, link and path routing matrix, the
undefined-start Hessian fallback, and dense/sparse comparisons checked with
the ported oracle and checker. They also cover the fixed barrier (ADR 0012) and
the polish of the interaction barrier bias.
