# Retreat from a failed bracket point (#285)

Evidence for letting the profile search bisect inward when the refit at a
bracket point fails (ADR 0019, second amendment of 2026-12-11). Library code
`b9cfbb2`, numpy 2.5.4, SciPy 1.18.1, `OMP_NUM_THREADS=1`, `random_state=0`.

| File | Shows |
|---|---|
| `measure.py` | Every interval side of one group of fits on one solver, with each refit's value and time. |
| `prototype.patch` | The retreat. It returns `±inf` when the retreat uses up its budget; the decision makes that an inner-fit failure. |
| `condense.py` | One row per side, today and with the retreat. On truncated fits `f_ref` is the likelihood ratio minus its critical value at the endpoint, from the best of 12 auglag starts. |
| `tabulate.py` | Totals. Output in `results/table.txt`. |
| `replay.py` | The implementation (#286) against the recorded runs, side by side. Output in `results/replay.txt`. |

Groups, each with auglag, SLSQP and trust-constr:

- `ev`: the ticket's 80 interval-censored fits, both extreme-value bases, orders
  4 and 6, n = 40 and 120.
- `other`: 330 fits at n = 40, orders 4 and 6, five seeds each: narrow (other
  four bases) and wide intervals, 50 % right censoring, exact data, a scaling
  term (all six bases), and left truncation (all but exponential).

To rerun, apply the patch to a copy of the library and run `measure.py GROUP
SOLVER RAW/GROUP.TREE.SOLVER.jsonl 14` with `PYTHONPATH` on each tree (`base`,
`proto`), then `condense.py RAW`.

`f_ref < -0.1` means the search finds a better maximum, so the endpoint is short
of the interval over all maxima. Timings come from 14 processes on one machine.
