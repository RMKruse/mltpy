# Kink certificate in the library gate: discovery evidence (#276)

Evidence for [Should the library gate issue the kink
certificate?](https://github.com/RMKruse/mltpy/issues/276), ADR 0018 and ADR
0014's Decision 13. Throwaway prototype, not library code: `prototype.py`
patches `optimizer._verify_point` in-process. Discovery evidence only; the
judgement holdout is pre-registered in ADR 0018.

Measured at `4dc47de`, Apple M5 Pro, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0`, five or six
processes at a time.

```
PYTHONPATH=src python research/kink-library-gate/prototype.py --seeds dev \
    --out on_i.jsonl --shard i/5            # --off: the library unpatched
PYTHONPATH=src python research/kink-library-gate/second_order.py i/5
PYTHONPATH=src python research/kink-library-gate/inference.py i/6
cd research/kink-library-gate && python summarise.py   # results/summary.txt
```

- `results/on.jsonl.gz`, `off.jsonl.gz`: #274's development holdout (118
  designs × 3 solvers), gate on and off. Summary in `results/summary.txt`.
  Verified returns 41 → 340; verified returns above a lower held point 41 → 0;
  failure retries 951 → 46; 8 returns rise (8.5e-9 to 1.6e-3), all on fits that
  ran fewer retries; `distinct_verified_objectives ≥ 2` on 0 → 96 of 210
  truncated fits. Fourteen library-verified returns are refused by the test
  checker, all for "smooth gradient disagrees with oracle".
- `results/second_order.jsonl.gz`: 545 kink-verified points, distinct in F per
  fit, on the shift strata (not interaction). `mineig` is the smallest
  eigenvalue of the Lagrangian Hessian on the null space of the pins, the
  strongly active rows and the strictly interior kink rows: none is below
  −1e-9. `errs` is the largest gap between the library's smooth gradient and
  central differences of the oracle's `F_smooth` at steps 1e-3, 1e-4 and 1e-5:
  at most 2.6e-6, 2.6e-8 and 1.5e-9.
- `results/inference.jsonl.gz`: covariance, sandwich, inverse score
  cross-product (`opg`) and profile intervals on the first two designs of each
  stratum × censoring × n cell, auglag and trust-constr, gate off and on.
  Profiles are on n = 100 shift designs only. auglag: 0 → 16 of 16 designs
  with every interval finite. trust-constr: 0 → 10 of 16, and
  `confint(type="profile")` raises a bare `ValueError` on 3 (off) and 4 (on)
  truncated designs, because a refit pinned next to θ̂ lands in another basin.
