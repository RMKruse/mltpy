# One threshold loop for both certificates (#332)

The library gate (`verify`, ADR 0015) and the kink certificate (`verify_kink`,
ADR 0018) now screen a point with `_feasible_rows` and take their evidence from
one loop over the activity thresholds, `_sweep`. The criterion: no verdict moves
across the suite.

## Tools

- `gate_diff.py`: pytest plugin. At every `verify` and `verify_kink` call of the
  suite it also runs the base function on the same arguments and compares the
  two records byte for byte. The inputs are the same by construction, so unseeded
  fits and shared fixtures add no noise, unlike a before/after log of two runs.
- `report.py LOG_DIR`: verdict moves and record differences of such a run.
- `readings.py`: random small problems with dependent rows, to compare the two
  certificates' readings of MFCQ.

## Results (base `3f9521d`, 2026-12-31)

- **49,769 gate calls** (47,242 smooth, 2,527 kink): no verdict, reason, residual,
  multiplier, margin or exception differs, apart from:
  - `per_threshold[τ]["ranks"]`, which the smooth gate now also records under
    LICQ, as the kink certificate always did;
  - the two calls of
    `test_nonfinite_point_is_rejected_by_the_certificate_itself`, a new test of
    the first drift below. The base raises `ValueError` there.

  `report.py` exits 1 on those two calls. The number of calls depends on the
  number of xdist workers, because each worker sets up its own shared fixtures.
- Under the plugin, `test_one_mfcq_lp_per_distinct_active_set` fails: it counts
  LP solves, and two gates solve twice as many. It passes without the plugin.
- `readings.py`: 5,000 draws, 588 of them qualified under MFCQ and 2,246 not
  qualified. The two certificates never disagree on the qualification.

## The two drifts

- **Finite θ: aligned.** The kink certificate did not check it. No ADR asks for
  the omission, and `optimizer._verify_point` returns the smooth gate's
  `rejected` before it reaches the certificate, so no fit is affected. A direct
  call with a nonfinite θ is now `rejected`; it raised before.
- **Where MFCQ is read: kept.** The smooth gate reads MFCQ at all three
  thresholds once LICQ fails at one, and rejects a per-threshold mix (ADR 0015,
  Decision 3). The kink certificate reads it only where LICQ fails (ADR 0017,
  Decision 4; ADR 0018, implementation record). The active sets are nested and
  t* can only fall as rows join, so in exact arithmetic both readings qualify the
  same points. They differ in the margins solved for and recorded.

A third difference is also required and kept: when the residual gates fail at
every threshold under MFCQ, the smooth gate says `inconclusive` (ADR 0015,
Decision 3) and the kink certificate `rejected` (ADR 0018, Decision 5).
