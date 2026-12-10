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

# Implementation: development, holdout and bit-identity (#279)

Evidence for [Library gate issues the kink certificate, with a pre-registered
holdout](https://github.com/RMKruse/mltpy/issues/279) under ADR 0018's
Pre-registration. **L1–L4 and the cost gate pass on the fresh holdout, so the
certificate is adopted.** The gates' numbers are in ADR 0018's implementation
record and `results/summary_fresh.txt`.

Measured on `v0.6.0` at `ddbbcec` (base) and the same tree plus this change
(`optimizer.py` sha256 `6a16417b…`, `_convergence.py` `1c008110…`, `_kink.py`
`50edf79b…`). Environment, threads and seed as above; the two trees ran
interleaved, four shards each.

- `holdout.py`: #274's harness with the pre-registered seeds, the fields the
  gates need, and the checker's judgement of every held point below a verified
  return (L2).
- `judge.py`: L1–L3, the holdout half of L4, the cost gate and the recorded
  quantities.
- `suite_l4.py`: L4 on the suite, from `research/kink-certificate/suite_log.py`.
- `profiles.py`: profile intervals on 16 designs (recorded, not gated).
- L4's corpora use `research/kink-polish/identity.py` and
  `compare_identity.py`.

```
PYTHONPATH=<tree>/src python holdout.py --seeds fresh --smoke      # each tree
PYTHONPATH=<tree>/src python holdout.py --seeds {dev,fresh} \
    --out results/{dev,fresh}_{change,base}_i.jsonl --shard i/4
python judge.py "results/fresh_change_*" "results/fresh_base_*"
PYTHONPATH=<tree>/src python ../kink-polish/identity.py {shift,interaction} \
    OUT_i.jsonl --shard i/4                                        # each tree
PYTHONPATH=<tree>/src python profiles.py results/profiles_<tree>.jsonl
```

The development run (`results/summary_dev.txt`) reproduces the prototype: 340
verified returns of 354, the same 8 rises, and 41 → 0 returns above a certified
held point. It passed every gate and raised no question of reading.

`results/identity.txt` and `results/suite_l4.txt` hold L4's other two parts, and
`results/profiles_{base,change}.jsonl.gz` the profile intervals.

`prototype.py` and `inference.py` patch the gate as it was at `4dc47de` and do
not run on later trees.
