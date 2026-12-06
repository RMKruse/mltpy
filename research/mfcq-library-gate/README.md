# The library gate under MFCQ (#247)

Evidence for
[Library gate verifies rank-deficient fits under MFCQ](https://github.com/RMKruse/mltpy/issues/247),
the implementation of ADR 0015. The base is `716643a` (source sha256 `982626c3…`);
the change's source has sha256 `15eae257…`. Python 3.13.13, NumPy 2.5.4,
SciPy 1.18.1, macOS 26.6.2 arm64. The cost figures were measured on an
otherwise idle machine, one fit at a time.

## Answer

- **Full-rank points are bitwise unchanged.** In the suite-wide log, every
  LICQ record that occurs in both runs has identical pre-existing fields. The
  only addition is `constraint_qualification = "LICQ"`.
- **216 suite points move from `inconclusive` to `verified`, and none leaves
  `verified`.** All of them are MFCQ points with min t* ≥ 0.040, in 14 test
  files, all exponential (shift, scaled, interval and interaction).
- **The test checker certifies every MFCQ-verified point.** `cert_log.py`
  rebuilds each fit as an oracle design, using the gate's own rows and the
  oracle gradient by complex step. All 569 MFCQ-verified gate records in the
  final suite (234 distinct points, the new tests included) are
  MFCQ-certified, with t* equal to the library's and gradient agreement
  ≤ 1.1e-15. The only records not judged are the two direct-call unit tests
  that have no fit.
- **Suite totals:** the base logs 27,618 gate calls and the change 26,666,
  because ended retries no longer run. On the change, 25,320 records are
  LICQ and 602 MFCQ. Of the MFCQ records, 571 are verified and 31 fail
  the residual gates. The 67 records with no qualification are 38 rejected on
  primal feasibility, 16 outside the MFCQ class (rank veto kept) and 13 below
  the margin floor.
- **Every witness the ticket names verifies** (`replay.py` →
  `results_after.json`). Each one reports `converged=True`,
  `constraint_qualification = "MFCQ"`, no `ConvergenceWarning`, and the
  checker certifies it:
  - the four nonzero-offset interval designs, on auglag and SLSQP
    (t* 0.82–1.0);
  - the 62 all-active scaled fits of
    `degenerate-support-mle/structure/breadth.json` (t* ≥ 0.097);
  - the unscaled constant-offset design at n = 10³ and 10⁴ (t* 0.16 and
    0.15);
  - all 36 sparse-support cells and the scaled n = 10⁴ probe
    (`tier_after.json`).
- **Stays `inconclusive`** (unit tests in `tests/test_convergence_gate.py`):
  - duplicate rows at a non-stationary point;
  - opposing rows (t* = 0);
  - dependent equality rows;
  - a failed LP;
  - a rank-deficient exponential `Polr` fit (empty lowest level), where MFCQ
    alone would verify it at t* = 0.32. The class exclusion keeps it out.

  A Laplace kink keeps its `unverified:` override. A full-rank singleton with
  t* = 1e-6 stays verified through LICQ.

## Cost

auglag, `random_state=0`, constant offset 0.2, order 6, two normal
covariates (`results_before.json`, `results_after.json`, set `cost`):

| Design | Fit before | Fit after | Gate before (calls) | Gate after (calls) | Retries before → after |
|---|---:|---:|---:|---:|---|
| unscaled, n = 10⁴ | 2.97 s | 0.82 s | 0.008 s (13) | 0.112 s (4) | 3 → 0 |
| unscaled, n = 10⁵ | 62.9 s | 9.1 s | 0.057 s (11) | 0.93 s (5) | 3 → 1 |
| scaled, n = 10⁴ | 3.20 s | 0.98 s | 0.012 s (13) | 0.115 s (4) | 3 → 0 |

Per call, the gate grows by the LP: about 0.03 s at 10⁴ active rows and
0.19 s at 10⁵, as ADR 0015 measured. Each fit still gets much faster, because
the failure retries that verification now ends no longer run.

The #210 resource tier (`sparse-support-acceptance/run.py`):

- **After** (`tier_after.json`): exit 0. All 36 cells and the scaled probe
  are accepted by the checker and report `converged=True`; before, none
  did. Peak RSS is 180 MiB for the cells, 184 MiB for the scaled probe and
  818 MiB for the n = 10⁵ shift fit (budgets 1, 1 and 2 GiB). The slowest
  cell takes 3.2 s; the interaction cells with `max_restarts=3` take 2.9 s,
  where they took 8.4–9.4 s.
- **The n = 10⁵ shift fit** takes 26.5 s on the change, from one verified
  attempt. On the base it took 89.3 s, run alone as a worker with
  `converged=False`.
- **Before** (`tier_before.json`): the base run exceeded the 90 s kill on the
  n = 10⁵ shift fit (90.06 s) while other jobs were running, so the harness
  exited non-zero on the base. This is the margin noted in #210 (86.5 s
  against 90 s); the change removes it.

## Files

| File | Content |
|---|---|
| `replay.py` | The witness sets and the cost set, run against either source tree. |
| `results_before.json`, `results_after.json` | Its records: the base runs the cost set only. |
| `tier_before.json`, `tier_after.json` | The #210 resource tier on the base and the change. |
| `verdict_log.py`, `cert_log.py` | pytest plugins: library verdict log; checker certification of MFCQ-verified gate points. |
| `verdict_diff.py` | The suite-wide verdict diff and certification summary. |

The suite logs (about 7 MB each) are not kept; `verdict_diff.py`'s docstring
gives the commands that regenerate them.
