# The model reads the fit's pins (#299): agreement check

#299 puts each fit's fixed coefficients (ADR 0010), the `pins` of its
`_rows.FitRows`, on `OptimizationResult.fixed_coefficients`, and has the
model read them instead of deriving them a second time (`fit()`) and a third
time (`_profile_bounds`) from `optimizer_config` and the training data. The
issue asked for the old and new sources to be compared across the whole
suite **before any consumer changed**. Any disagreement would stop the work.

## Files

- `pin_parity.py`: a pytest plugin. It keeps the model's derivation as it
  was at `cb442ff`, and checks it against `result_.fixed_coefficients`:
  - after every successful `fit()`: `sorted(fixed_coefficients)` against
    `_fixed_idx_`, and the full `{index: value}` mapping against the old
    derivation;
  - on every `_profile_bounds(j)` call: the result's pins against the old
    derivation on `_profile_base_config()`, and the returned bounds against
    the bounds the old code computes.
- `summary.py`: counts the plugin's lines and exits 1 on any disagreement.

## Run

```bash
PYTHONPATH=<tree>/src:research/fixed-coefficients-299 PIN_LOG=<dir> \
  .venv/bin/pytest tests/ -q -p pin_parity -p no:cacheprovider
python research/fixed-coefficients-299/summary.py <dir>
```

The JSONL logs are not committed.

**Before** (the producer only: `fixed_coefficients` set in `_optimize_held`,
`model.py` unchanged): 8481 passed, 36 skipped.

| check   | pinned | unpinned | tests |
|---------|-------:|---------:|------:|
| fit     |    139 |     1425 |  1243 |
| profile |     55 |      337 |   155 |

There were **0 disagreements.** On every fit, `sorted(result.fixed_coefficients)`
equals the `_fixed_idx_` that `fit()` derived, and the values agree too. On
every profile-bounds call, the result's pins equal the pins `_profile_bounds`
derived. The pinned fits include user pins, `lower` / `upper`, squeezed
coefficients (`TestSqueezedCoefficient`), forced coefficients on linear rows
(`TestForcedCoefficient`) and on scaled rows (`TestScaledForcedCoefficient`),
and the all-fixed path.

**After** (`model.py` reads `result_.fixed_coefficients`, plus the new
tests): 8519 passed, 36 skipped. The plugin made 1953 checks outside
`TestModelReadsResultPins`, and all of them agree, including every returned
profile bound. The checks inside `TestModelReadsResultPins` disagree on
purpose: those tests pull the config and the result apart, one by replacing
`optimizer_config` after the fit, the other by emptying the result's pins.
That is how they show the model reads the result.
