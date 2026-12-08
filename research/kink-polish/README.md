# Kink-aware active-set polish: development, holdout and bit-identity (#274)

Evidence for [Laplace kink fits get the kink-aware active-set polish, with a
pre-registered holdout](https://github.com/RMKruse/mltpy/issues/274) on map
#176, under ADR 0008's amendment of 2026-12-08. The gates, demotion rules and
recorded quantities were pre-registered there and in the
[resolution of #273](https://github.com/RMKruse/mltpy/issues/273#issuecomment-7531455980).
**P1–P4 and the cost gate pass on the fresh holdout, and no demotion rule
applies, so the polish is adopted as decided.** That holds with the
development record's rule and readings, which RMKruse decided after the
development run and before the fresh run (ADR 0008, "Development record").

Measured on `v0.6.0` at `69c7108` plus this change (src as committed with this
directory; `optimizer.py` sha256 `b2b9d563…`). Apple M5 Pro, macOS 26.6.2
arm64, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0` at library
defaults. The base tree is `69c7108`'s `src`. For timing, the change and the
base ran interleaved, four shards each. References: R 4.6.1, mlt 1.8.4,
basefun 1.2.6.

## Scripts

- `holdout.py`: #271's generator, strata, candidate capture and checker
  judgement (`research/kink-certificate/holdout.py`, imported). `--seeds dev`
  is #271's holdout, and `--seeds fresh` the judgement holdout: seeds 28–42
  for truncated, 28–32 for truncated-weighted, 28–30 for scaled and convex,
  and 28–33 for interaction, 118 designs. Each fit also records:
  - every `active_set_polish` call (kink block, converged, reason, kink rows
    held);
  - the solver message;
  - for a point not kink-certified only because the smooth gradient
    disagrees, the `sign_aligned` diagnostic (below).

  `--smoke` fits one design per stratum and prints only whether it ran.
  `--export-r` writes the exact cells for R. `--kink-max-iter` and
  `--solvers` are development options.
- `summarise.py`: the gates, the demotion rules and the recorded quantities,
  under the decided readings (its docstring).
- `identity.py` and `compare_identity.py`: bit-identity of non-kink fits on
  #180's 302 shift designs and #255's 192 interaction configurations, × 3
  solvers. Each compares the raise, θ, the log-likelihood bits, the verdict,
  the returned solver and the full candidate sequence (every `_candidate_rank`
  call, with its point's θ hash). `kink_moves.py` lists the kink fits whose
  log-likelihood fell.
- The suite: `research/kink-certificate/suite_log.py` and `suite_diff.py`.

The JSONL results are stored gzipped. `summarise.py` and
`compare_identity.py` read either form, so the globs below match both.

```
python holdout.py --seeds fresh --smoke                 # on each tree
python holdout.py --seeds fresh --out results/fresh_change_i.jsonl --shard i/4
PYTHONPATH=<base src> python holdout.py --seeds fresh \
    --out results/fresh_base_i.jsonl --shard i/4
python holdout.py --seeds fresh --export-r DIR
Rscript ../laplace-shift-trust-constr-hessian/r_reference.R DIR results/r_reference_fresh.json
python summarise.py --change "results/fresh_change_*" --base "results/fresh_base_*" \
    --r results/r_reference_fresh.json                 # results/summary_fresh.txt
python identity.py {shift,interaction} results/id_<corpus>_<tree>_i.jsonl --shard i/4
python compare_identity.py "results/id_shift_change_*" "results/id_shift_base_*"
```

## Development (#271's holdout, `results/dev_*`)

The first development run showed three things.

- **P1, truncated clause.** Per solver, SLSQP (22 → 16) and trust-constr
  (48 → 38) cannot halve. Their verified returns above a held lower point are
  half the base count by themselves (11 and 24), and no polish moves them.
- **A verified point slid off.** On SciPy-refined attempts the polish
  re-polished every verified return. On SLSQP, `trunc_right` n = 1000 seed 23,
  it slid 0.05 along a flat direction (ΔF = −1.5e-13). There the strict
  checker's acceptance and MFCQ certificate were lost.
- **P3's checker clause.** Read literally, it fails by construction: points
  that move onto the kink go from MFCQ `not certified` to `out of class`.

RMKruse decided, before the fresh run:

- On attempts where the plain polish would not run, a candidate holding no
  kink row is not offered.
- P1's truncated clause is pooled over solvers.
- P3's checker clause means no certification is lost.

The iteration limit stays 30 (`devexp_iter100_*`: with 100, trust-constr
44 → 41 misses). With the rule, the development run passes every gate, and no
SLSQP or trust-constr verified return moves.

## Fresh holdout (`results/fresh_*`, `results/summary_fresh.txt`)

The smoke fit ran on every stratum on both trees, and no results were
examined before the run. Gaps are per unit weight against the best F of any
route (either tree, mlt 1.8.4).

| Gate | Result |
|---|---|
| P1 | Returns > 1e-9 above the best: auglag 98 → 7 (halves), SLSQP 24 → 12, trust-constr 88 → 48; truncated strata pooled 122 → 58 (halves). **Pass** |
| P2 | No returned F rises by more than 1e-12; nothing newly raises. **Pass** |
| P3 | No `verified` verdict moves; no strict `accepted`, convex or MFCQ `certified` lost (moves: MFCQ `not certified` → `out of class` 20, strict `rejected` → `inconclusive` 3). **Pass** |
| P4 | No exact cell's return lies more than 1e-9 above mlt 1.8.4 on the change, except trust-constr seed 30 n = 1000 (+0.51, as on the base). The base had 7 more such cells, up to 1.95e-3 above, which the change brings 6e-10 to 6e-8 below R. **Pass** |
| Cost | Median ratio per solver × stratum 0.72–1.30 (SLSQP interaction worst); every cell ≤ 1.5. **Pass** |

Demotion rules: SLSQP passes the cost gate, has returns improving by more
than 1e-9, and its kink-certified returns rise from 74 to 103, so it stays.
The scaled stratum passes P1 and the cost gate, so it stays.

### Recorded, not gated

Kink-certified points per solver, base → change, summed over strata. The
figure in brackets also counts the sign-aligned diagnostic.

| Solver | Returned | Lowest held |
|---|---|---|
| auglag | 15 → 105 (112) of 118 | 15 → 107 (114) |
| SLSQP | 74 → 103 (110) | 77 → 109 (116) |
| trust-constr | 20 → 70 (76) | 30 → 93 (99) |

By stratum on the change, returned points:

| Solver | convex | scaled | interaction | truncated | truncated-weighted |
|---|---|---|---|---|---|
| auglag | 18/18 | 18/18 | 5 (12)/12 | 54/60 | 10/10 |
| SLSQP | 18/18 | 18/18 | 5 (12)/12 | 53/60 | 9/10 |
| trust-constr | 15/18 | 12/18 | 6 (12)/12 | 33/60 | 4/10 |

Kink-aware polish convergence, untruncated and truncated:

| Solver | Untruncated | Truncated | Non-converged |
|---|---|---|---|
| auglag | 192/192 | 553/555 | iteration limit |
| SLSQP | 192/192 | 544/547 | iteration limit |
| trust-constr | 153/192 | 372/496 | mostly the iteration limit, from raw `maxiter` points far from the optimum |

trust-constr returns more than 1e-4 above the best:

- base: 42 unpolished and 24 verified smooth points;
- change: 17 unpolished, 24 verified, and 2 polished onto the kink in another
  basin.

Verified returns above a held lower point are unchanged: trust-constr 24,
SLSQP 6, auglag 3. That is #267's flaw, which waits on library adoption of
the kink certificate.

**The sign artefact (test-side).** The checker's kink certificate takes the
smooth part's gradient as the library gradient minus `Σ sign(hᵢ) wᵢ∇hᵢ`, using
the oracle's sign. On a row the polish holds at `|h| ~ 1e-16`, the library's
and the oracle's `h` can round to opposite signs. The certificate then reports
"smooth gradient disagrees with oracle" at a point that is certified once the
sign is aligned. This happens at 20 returned points (auglag 7, SLSQP 7,
trust-constr 6), all of them on interaction designs. `sign_aligned`
recomputes the certificate with the library gradient re-signed on those rows
(the gate's `h`, `_laplace_exact_rows`). It is a diagnostic. The checker's
verdict is the one reported, and the checker is unchanged.

## Bit-identity

- **Shift corpus** (#180, 302 designs × 3): 906 fits. All 798 non-kink fits
  are identical in θ, log-likelihood bits, verdict, returned solver and the
  full candidate sequence. Of the 108 kink fits, 73 improve and 30 keep θ.
  One moves θ at equal log-likelihood. Four auglag fits fall by at most
  8.5e-14 in total log-likelihood, within the polish's allowance, verified →
  verified.
- **Interaction configurations** (#255, 192 × 3): 576 fits. All 480 non-kink
  fits are identical. All 96 kink fits improve, and 7 go from `rejected` to
  `inconclusive` (near-kink label).
- **Test suite.** No shared (test, θ) key changes its library verdict, and
  none leaves `verified`. Strict and `accept` verdicts on shared keys do not
  move (`results/suite_diff.txt`: K3 PASS). Every test whose run-only multiset moves is
  one of two kinds. Either it is a Laplace kink test, or it moves between two
  runs of the base tree as well: an unseeded search, hypothesis, or
  `test_trust_constr_objective_hessian` with `random_state=None`.
