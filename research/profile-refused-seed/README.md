# Profile bracket seed where vcov() is refused or ridged (#260)

Evidence for the ADR 0014 amendment of 2026-12-07 (Decisions 11–12). Code
`aa612b5`, numpy 2.5.4, scipy 1.18.1.

```bash
.venv/bin/python research/profile-refused-seed/seed.py research/profile-refused-seed
```

`seed.py` fits the #240 exponential vertex witnesses (n = 1000, order 6,
offset 0.2; unscaled, where `vcov()` returns R's ridge, and scaled, where it
refuses) on auglag, SLSQP and trust-constr. It then profiles every coefficient
(`parm=None`) under three seeds: today's SE, the small seed
1e-4·max(1, |θ̂_j|), and 1/√H_jj with the small seed where H_jj ≤ 0. The two
prototypes replace the SE only where `vcov()` is refused or ridged. The output
is `seed.json` (intervals, refit counts, times, warnings) and `seed.out`.

## Findings

| Fit | Today | Small seed | 1/√H_jj |
|---|---|---|---|
| unscaled (ridge), each solver | 8 `nan` sides (θ₀ both, θ₁–θ₆ lower; first points near −1130); 115 refits | 2 `nan` sides (θ₀); 263 refits | 2 `nan` sides (θ₀); 149 refits |
| scaled (refused), each solver | raises before any refit | 2 `nan` sides (θ₀); 285 refits | 2 `nan` sides (θ₀); 163 refits |

- Small seed and 1/√H_jj agree to 2.0e-7 (brentq xtol 1e-6). On the unscaled
  vertex, the small seed agrees with today's finite sides to 1.8e-7.
- Across solvers the small-seed intervals agree to 1.9e-10 (unscaled) and
  1.8e-9 (scaled).
- H_jj of both β is exactly 0 at the vertex on every solver, so 1/√H_jj
  falls back there. A tiny positive H_jj would overshoot, which is why the
  small seed was chosen.
- θ₀ stays `nan` under every seed. Its lower side is past the support floor,
  and the pinned refit at the floor is `inconclusive`, because pinning θ₀ there
  forces β = 0. ADR 0010 Decisions 10–11 (#262) resolve both.
- Wall time with the small seed: SLSQP 6–7 s, trust-constr 23–30 s, auglag
  33–51 s for the whole `parm=None` call.
