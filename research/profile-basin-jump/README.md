# Profile intervals and basin jumps (#280)

Evidence for ADR 0019 and ADR 0012, Decision 10. `common.py` builds the 16 shift
designs at n = 100 of `research/kink-library-gate/profiles.py` (4 truncated).
Every script takes the library from `PYTHONPATH` and imports `common.py` from
this directory. Use `OMP_NUM_THREADS=1`.

| File | Tree | Shows |
|---|---|---|
| `mechanism.py` | `f79c9f1` | trust-constr refits pinned at θ̂_j, with SciPy's slack start and trust radius changed one at a time. Only the slack start matters. |
| `scope.py` | `f79c9f1` | The same shortfall over six base distributions, scaling and three solvers. Only truncated trust-constr fits lose their basin. |
| `intervals.py`, `compare.py` | both | Every interval before and after. |
| `continuation.py` | this change | The prototype in which each refit also starts from the nearest one solved. It turns the jump check off, so that both variants return endpoints. |
| `profile_log.py` | both | pytest plugin that logs the suite's profile intervals, for the bit-identity check. |

`results/` holds the outputs. `python compare.py BASE NEW [CONTINUATION]` reads
the unpacked `.jsonl` files.
