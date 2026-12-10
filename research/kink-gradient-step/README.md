# Kink certificate: the oracle's smooth gradient by complex step (#277)

Evidence for [Kink certificate checker: a gradient step that stays off nearby
kinks](https://github.com/RMKruse/mltpy/issues/277) on map #176, under ADR
0017's amendment of 2026-12-10. The test checker's `∇F_smooth` was Richardson
at step 1e-3, whose stencil can cross the h = 0 of a nearby censored or
truncated Laplace term. It is now a complex step on the side each h lies on.
The change is test-side only; the library is unchanged.

Measured on `v0.6.0` at `4bd896c` (before) and the same tree plus this change
(after). Apple M5 Pro, macOS arm64, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0`.

```
PYTHONPATH=src python research/kink-polish/holdout.py --seeds {dev,fresh} \
    --out OUT_i.jsonl --shard i/4                       # on each tree
python research/kink-gradient-step/compare.py "BEFORE*" "AFTER*"
PYTHONPATH=src python research/kink-library-gate/prototype.py --seeds dev \
    --out proto_i.jsonl --shard i/4                     # change only
python research/kink-gradient-step/compare.py --gate \
    research/kink-library-gate/results/on.jsonl.gz "proto*"
```

- `results/dev.txt`, `results/fresh.txt`: #274's two holdouts, rejudged. All
  2 × 354 fits replay bit for bit. The moves are 13 returned and 14 lowest-held
  points (development), and 6 and 7 (fresh), all truncated designs, each
  `kink: not certified → certified` and `accepted: False → True`. The largest
  gap to the library's gradient falls from 1.1e-6 and 2.4e-7 to 1.9e-15,
  leaving aside the 19 and 20 points where a roundoff row's sign flips (#275).
  What stays `not certified` is two trust-constr fits on the fresh holdout,
  which fail the first-order gates.
- The fresh "before" run reproduces #275's stored
  `research/kink-roundoff/results/fresh_rejudge_*` with no difference, so it is
  not stored again. The development "before" run is stored
  (`results/dev_before.jsonl.gz`), because #274's own was judged before #275.
- `results/gate.txt`: #276's prototype of the library gate on the development
  holdout. Same returned θ on all 354 fits. The checker accepts all 340
  prototype-verified returns, where it refused 14 of them.
- `results/suite_diff.txt`: `research/kink-certificate/suite_log.py` and
  `suite_diff.py` on both trees. No shared strict or `accept` verdict moves
  (634 and 441 keys); the 8 keys in one run only are the new regression test.
  Library-side differences are the run-to-run noise of unseeded and hypothesis
  tests.
