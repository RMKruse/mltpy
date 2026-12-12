# One fit's rows: `FitRows` (#296), before/after suite comparison

#296 moves every shift fit's row and pin construction into one object,
`mltpy._rows.FitRows`, built once per `_optimize_held` call. The gate, the
polish and every solver path take their views from it. This folder checks
that the refactor moves no verdict, and no θ except where a bound and a pin
fix the same coefficient: before #296 auglag kept both rows there, the
`lower` / `upper` boundary row and its own pin row, so its `C_eq` held one
row twice.

## Files

- `fit_log.py`: a pytest plugin. It logs one JSONL line per
  `optimizer._optimize_held` return (full θ bytes, verdict, solver, whether a
  `lower` / `upper` bound falls on a coefficient `fixed_params` pins) and one
  per `mltpy.optimizer.verify` call (θ bytes, verdict).
- `diff.py`: compares two logs per test and exits 1 on a verdict move, an
  unexpected θ move, a bound-and-pin move beyond `rtol = 1e-6`, or a changed
  fit count.
- `summary.json`: the output of `diff.py` for the run below.

## Run

Before: `git archive` of `e3c1651` (the parent of the #296 commit),
extracted to a scratch directory. After: the #296 tree. Each was run as

```bash
PYTHONPATH=<tree>/src:research/fit-rows-296 FIT_LOG=<run>.jsonl \
  .venv/bin/pytest tests/ -q -p fit_log -p no:cacheprovider
python research/fit-rows-296/diff.py before.jsonl after.jsonl \
  --noise before_rerun.jsonl --noise targeted_1.jsonl ... --noise targeted_5.jsonl \
  --out research/fit-rows-296/summary.json
```

The before tree ran the whole suite twice (`before`, `before_rerun`), and
the three tests listed below five more times (`targeted_1` … `targeted_5`),
as noise controls. The JSONL logs (about 60k lines each) are not committed.
Suite results: before 8788 passed, 36 skipped (both runs); after 8824
passed, 36 skipped (the 36 new tests are `tests/test_rows.py`).

## Result

`diff.py` exits 0. From `summary.json`:

| | count |
|---|---|
| tests with fits, before / after | 2547 / 2553 |
| tests only after (new, `tests/test_rows.py`) | 6 |
| nondeterministic tests (excluded) | 78 |
| fits compared (deterministic tests) | 9515 |
| fits bit-identical | 9514 |
| verdict moves (fit or gate) | 0 |
| unexpected θ moves | 0 |
| bound-and-pin fits | 6 |
| bound-and-pin θ moves (all within `rtol = 1e-6`) | 1 |
| changed fit counts | 0 |

The one moved fit is the bound-and-pin case:
`test_compatible_boundary_pins[auglag]` (`lower` and `fixed_params={0: …}`),
θ moved by at most 5.6e-17 (relative 1.8e-16), with the same verdict. Its
auglag problem lost the duplicate equality row. The other five bound-and-pin
fits are bit-identical: `test_compatible_boundary_pins` on SLSQP and
trust-constr, whose rows did not change, and the three
`test_order1_pin_sources[*-all_three]` fits, whose pins cover every
coefficient, so no solver runs (ADR 0010, Decision 8).

**Nondeterministic tests.** 78 tests log different θ (or verdicts) on two
runs of the unchanged before tree, so a before/after difference in them
says nothing about #296. They are the families listed as run-to-run noise
in earlier verdict diffs: `test_trust_constr_objective_hessian` (62; its
fake `minimize` never converges, so the unseeded failure retries draw a
fresh state each run), `TestOptimizeReproducibility` and the
unseeded-search replay tests (`random_state=None`), the hypothesis tests,
`test_rank_deficient_exponential_polr_fit_stays_inconclusive` and
`TestOptimizeVerboseNonConvergence`. Three of them
(`test_recorded_seed_replays_restarts[None-False-auglag]` and two
`test_trust_constr_objective_hessian` cases with exponential left / right
censoring) agreed on the two full before runs by chance; the five targeted
reruns showed them nondeterministic too. Gate calls rose from 48,489 to
48,545, the new tests' calls plus noise.
