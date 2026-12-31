# ADR 0014 — Singular Hessians follow R's vcov.mlt

**Date:** 2026-11-24

**Status:** Accepted

**Contract:** decided with RMKruse on 2026-11-24, recorded on [Singular Hessians follow R's vcov.mlt: solve() test and ridge fallback](https://github.com/RMKruse/mltpy/issues/241)

**Implementation:** [Singular Hessians follow R's vcov.mlt: solve() test and ridge fallback](https://github.com/RMKruse/mltpy/issues/241), [#249](https://github.com/RMKruse/mltpy/issues/249) (Decision 6), [#253](https://github.com/RMKruse/mltpy/issues/253) (Decisions 7–8), [#254](https://github.com/RMKruse/mltpy/issues/254) (Decisions 9–10), [#266](https://github.com/RMKruse/mltpy/issues/266) (Decisions 11–12), [#278](https://github.com/RMKruse/mltpy/issues/278) (Decision 13)

## Context

On exact data the Laplace log-density `log(0.5) − |h|` has no curvature, so
the Hessian of the negative log-likelihood is `Σ a'(y_i) a'(y_i)ᵀ / h'(y_i)²`
only. The Bernstein basis is a partition of unity, so shifting every
coefficient by `c` moves `h` by `c` and leaves `h'` unchanged: the Hessian is
singular along `1`. The exponential log-density `−h` is linear too. The
monotonicity rows are differences (`D·1 = 0`), so active rows never remove
this direction.

`vcov()` treated a Hessian as singular only when `np.linalg.inv` raised. On the
Laplace witness of #230 (n = 30, order 4, at `4f7c81f`) the reciprocal
condition number is 1.7e-17; `inv` returned without error, and every
coefficient got the same SE: 7.4e7 (auglag), 5.9e7 (trust-constr). SLSQP got
negative variances. The bordered active-set form gave 2²⁶ for every
coefficient, and the pseudoinverse fallback gave 0.85–1.8, which treats the
flat direction as having zero variance. Profile intervals seeded their
brackets from these SEs, at ±1.76e8.

R `mlt` 1.8.4 detects the singularity. `solve()` refuses a matrix whose LAPACK
reciprocal condition number (1-norm, `dgecon`) is below `.Machine$double.eps`.
`vcov.mlt` then returns `solve(H + 1e-6·I)`, else `solve(H + 2e-6·I)`, warns
"Hessian is not invertible, an approximation is used", and stops with
"Hessian is not invertible" when both are refused or a diagonal entry is
negative. On the witness it reports SE ≈ 447 for every coefficient.

## Decision

1. **Singularity is R's test.** Wherever `vcov()` inverts, at `H` and at the
   bordered active-set matrix `K = [[H, A_aᵀ], [A_a, 0]]`, a matrix counts as
   singular when its reciprocal condition number from LAPACK `dgetrf` +
   `dgecon` (1-norm) is below machine epsilon, as in R's `solve()`. R never
   forms `K`, so for `K` the test runs on the congruent
   `D·K·D = [[H/s, A_aᵀ], [A_a, 0]]` with `s = ‖H‖₁` and
   `D = diag(s^(-1/2)·I, s^(1/2)·I)`: singular exactly when `K` is, and
   independent of the weight scale, which `vcov()` must not depend on (#201).
   A matrix the test accepts is inverted exactly as before.
2. **The last resort is R's ridge.** When `H` is singular and the active-set
   form is unavailable or singular too, `vcov()` returns `inv(H + 1e-6·I)`,
   else `inv(H + 2e-6·I)`, with a `UserWarning` that starts with R's text, and
   raises `RuntimeError` when both are singular. This replaces the
   pseudoinverse in `regularize="active"` and `"auglag"`.
3. **`regularize=None` raises on R's test**, not only on an exactly singular
   matrix.
4. **Unchanged.** The active-set form stays ahead of the ridge in `"active"`
   (after bare `H`) and `"auglag"` (before bare `H`) when R's test accepts the
   bordered matrix. A negative diagonal is still reported by
   `standard_errors()`, not by `vcov()`.

## Considered options

- **Refuse.** Raise, naming the flat direction, instead of returning numbers.
  Honest, but it diverges from R, and every Wald quantity and profile bracket
  on Laplace and unconditional exponential exact-data fits would fail.
- **Score-based standard errors (OPG/BHHH)** when `H` is singular. They are
  data-driven (3.4–3.9 on the witness), but this is a new estimator, a
  divergence from R, and a policy for when it applies.
- **Keep the pseudoinverse.** Rejected: it silently understates the variance
  along the flat direction.

## Consequences

- **The ridge sets the variance along the flat direction**, not the data: SE ≈
  `1/√(p·λ)` per coefficient (447 for p = 5, 500 for p = 4). The warning says
  so. These values match R.
- **Fits whose Hessian R's `solve()` refuses change**: Laplace and
  unconditional exponential exact-data fits, and any matrix with a condition
  number above about 4.5e15. Before, they returned a meaningless inverse, the
  pseudoinverse or the active-set form of a singular matrix. Every other fit
  is bit-identical.
- **Profile intervals on such fits** seed their brackets from the ridge SE.
  The Laplace refits are then mostly inner-fit failures, as before: since
  #205 a refit on a Laplace kink is unverified. *(Superseded twice: the bracket
  no longer uses the ridge SE, Decision 11, and the gate can verify such a
  refit, ADR 0018.)*
- **Exact diagonal matrices with a condition number above 4.5e15** are
  singular to R's test although they invert exactly; R refuses them too.
- **Open:** on unconditional exponential auglag fits the active support row
  removes the flat direction, and the pinned θ₀'s variance comes out as
  rounding noise either side of zero, so `standard_errors()` can raise
  "negative diagonal entries". This predates the ADR. Resolved by the #252
  amendment below.

## Amendment (2026-12-06, [#240](https://github.com/RMKruse/mltpy/issues/240)) — verified fits with an indefinite or singular Hessian

Decided with RMKruse on 2026-12-06. The question was whether a **verified**
fit whose active rows leave the Hessian indefinite or singular should get an
active-set or null-space covariance by default, instead of `inv(H)`, R's
ridge or the negative-diagonal refusal.

R `mlt` 1.8.4's `vcov.mlt` has no active-set branch. It is `solve(H)`, then
`solve(H + 1e-6·I)` and `solve(H + 2e-6·I)`, and it stops with "Hessian is not
invertible" when both are refused or any diagonal entry is negative.
`Hessian()` is the plain likelihood Hessian (`optimHess` on scaled models).
Evaluated at mltpy's θ̂ on the ticket's witnesses (code `9488313`):

| Witness | mltpy `vcov()` (`"active"`) | R `vcov()` |
|---|---|---|
| Truncated `features_27_s1`, as fit today: all three solvers verify θ̂ = (−4.164, −0.185 ×3, 4.411), and R's own fit lands at the same point; H positive definite | `inv(H)`, variances 1.259, 2.945, 4.470, 4.164, 2.642 | identical |
| The same data at the ticket's shallow point (NLL/n −0.3027; H eigenvalues −16.5 and −2.41) | negative diagonal; `standard_errors()` raises (since #253: `vcov()` refuses, see the #251 implementation record) | refuses |
| Exponential, unscaled, every support row active | ridge: variance 142857 per basis coefficient, 1e6 per β | identical |
| Exponential, scaled (H minimum eigenvalue −0.080) | ridge with negative diagonal; `standard_errors()` raises (since #253: `vcov()` refuses, see the #251 implementation record) | refuses |

R's own fits of both exponential designs end at logLik −Inf.

5. **Verified fits follow R too.** The default stays this ADR's sequence:
   `inv(H)`, the active-set form only when R's test refuses `H`, then the
   ridge, then the refusal. No covariance is substituted because a fit is
   verified or has active rows.
6. **The refusal says what happened.** On a verified fit, the negative-diagonal
   error states that θ̂ is a verified constrained optimum, held there by
   active constraints rather than curvature, and that R `vcov.mlt` refuses
   this Hessian too. It no longer suggests a saddle point. Unverified fits
   keep the existing text.

**Considered and rejected: the null-space covariance** `Z(ZᵀHZ)⁻¹Zᵀ`, with Z
spanning the null space of the active rows. It tolerates dependent rows, but
it is a new estimator and a departure from R. It gives zero variance to the
coordinates the active rows hold (θ₀ and β on the exponential vertex), where
the estimator's distribution is not normal, so any Wald covariance there is a
convention rather than an estimate. `regularize="auglag"` remains the opt-in
active-set form. Its docstring's claim that it mirrors R's `vcov.mlt` is
corrected: R has no such branch, and the tested Coxph match is empirical.

**Implementation record (2026-12-06, [#249](https://github.com/RMKruse/mltpy/issues/249)).**
Decision 6 is implemented with two refinements. First, the message says that
active constraints hold θ̂ only when the final certificate has an active
inequality row at some activity threshold. A verified point with none passes
first-order gates only, which cannot tell it from a saddle point, and its
message says so. Second, R is cited by its rule: `vcov.mlt` stops with
"Hessian is not invertible" whenever the inverse has a negative diagonal
entry. That holds in every `regularize` mode, whereas "this Hessian" would be
wrong where mltpy's bordered active-set form differs from R's matrix.
`sandwich_se()` splits on the verdict too. Its `B M B` is positive
semidefinite in exact arithmetic, so on a verified fit the message attributes
a negative entry to rounding in the bread. The R fixture `trunc_vcov_*`
(`reference/generate_reference.R`) records R's θ̂, `Hessian()` and `vcov()`
on the truncated witness, and R's refusal at the shallow point. R's auglag
stops 4e-5 (relative) short, at a point 1e-7 infeasible on the tied
coefficients, so covariance parity at `rtol=1e-6` is tested at R's θ̂, where
it holds to 3e-14.

**Left open:** profile `confint()` seeds its bracket from the standard errors,
so it raises before any refit wherever R refuses the Hessian, although a
likelihood-ratio interval does not need a positive definite Hessian.

Evidence: `research/vcov-indefinite-hessian/`.

## Amendment (2026-12-06, [#251](https://github.com/RMKruse/mltpy/issues/251)) — the refusal lives in `vcov()`

Until now `vcov()` returned a matrix with negative diagonal entries, and
`standard_errors()` was the only output that refused it. Every other consumer
used the matrix: `sandwich_vcov()`, `sandwich_se()`, `wald_test()` of both
types and `confband()`. R `mlt` 1.8.4 refuses in all of them, because its
`vcov.mlt` stops with "Hessian is not invertible" and `bread.mlt` is
`vcov(x) * nrow(x$data)`. At the two verified witnesses above where R
refuses, mltpy returned (code `7bd0622`, `research/sandwich-refusal/`):

- finite sandwich SEs and sandwich Wald tests. `B M B` is positive
  semidefinite for any symmetric `B`, so it hides the indefinite Hessian;
- information Wald statistics W < 0 with p = 1 (W = −65.6 on the truncated
  θ₄, −1411 on the scaled vertex's θ₆). A quadratic form in a covariance
  cannot be negative;
- zero-width confidence bands, because `confband()` clips `Var(η)` to 0.

7. **A sandwich with an indefinite bread is refused.** HC0's `B M B` is the
   delta-method variance of the linearisation θ̂ − θ* ≈ −H⁻¹ Σ sᵢ. That
   expansion assumes an interior maximum with a positive definite `H`, and
   so does its misspecified-model form, where `A = E[H]` is positive definite
   at the pseudo-true value. At a vertex held by active rows, the estimator's
   limit is a projection onto a cone; at an indefinite `H` the expansion
   points toward a saddle. `B M B` then has no inferential meaning, and
   keeping it as a documented divergence was rejected.
8. **`vcov()` refuses, in every `regularize` mode, by R's rule:** any strictly
   negative diagonal entry of the whole returned matrix, after the Decision
   1–4 sequence and ADR 0010's embedding. There is no eigenvalue test (R
   returns an indefinite matrix with a positive diagonal, and so does mltpy),
   no per-consumer subset (a positive entry of an indefinite inverse means
   nothing either), and no tolerance. Exactly zero fixed rows pass. Every
   consumer inherits the refusal through the one private path, with
   Decision 6's verified and unverified messages unchanged. `hessian_` stays
   available for diagnosis, as `Hessian()` is in R. `sandwich_se()` keeps its
   rounding message for a bread that passes.

**Considered and rejected:** keeping `vcov()` returning and refusing in each
consumer through a checked bread. That leaves `vcov()` as the one output
returning what R refuses, and it lets a future consumer forget the check,
which is how `confband()` and the information Wald test came to accept an
indefinite matrix.

**Sequencing.** On 29 of 160 unconditional exponential default fits, the
bordered active-set form (which R never builds) gives θ₀, whose exact
variance is 0 because the active support row pins it, a variance of about
−4e-17. Under Decision 8, `vcov()` would refuse there although R refuses
none of these fits. Implementation
([vcov() refuses where R's vcov.mlt refuses, and every consumer inherits it](https://github.com/RMKruse/mltpy/issues/253))
is therefore blocked by
[How should the bordered active-set covariance report a variance that is exactly zero?](https://github.com/RMKruse/mltpy/issues/252).
The profile-seed limitation above is unchanged.

Evidence: `research/sandwich-refusal/`.

**Implementation record (2026-12-06, [#253](https://github.com/RMKruse/mltpy/issues/253)).**
Decisions 7 and 8 are implemented in `model._vcov`, which builds the matrix
through `_vcov_matrix` (`_covariance.covariance` since #322, which reports the
refusal as `Covariance.refused` for `_vcov` to raise; the Decision 1–4 sequence, the #252 factored form and
ADR 0010's embedding, unchanged) and raises if any diagonal entry is strictly
negative. Every consumer goes through `_vcov`: `standard_errors()`, Wald
`confint()`, the profile bracket seed, the tram and `Polr` `summary()`
tables (which already printed their placeholder), `sandwich_vcov()`,
`sandwich_se()`, `wald_test()` of both types and `confband()`. Decision 6's
verified message and the unverified message moved from `_standard_errors`
into the shared check, with their text unchanged, so the table rows above
whose mltpy column reads "`standard_errors()` raises" now read "`vcov()`
refuses". `confband()` no longer clips `Var(η)` at 0: no fit in the suite
and no band in the #252 corpus (800 calls, 160 fits, every `what`) rounds
`J V Jᵀ` below zero, so the clip has no case left. Mode by mode, the
witnesses refuse where mltpy's matrix is R's: the shallow truncated point
under `"active"` and `None` (`inv(H)`), while its `"auglag"` bordered form,
which R never builds, is positive and returned; the scaled exponential
vertex under `"active"` and `"auglag"` on all three solvers (R's ridge),
while `None` keeps its singular-Hessian error. Every matrix `vcov()` returns
is the one it returned before, and on the 160 fits of
`research/sandwich-refusal/refusal_corpus.py` neither `"active"` nor
`"auglag"` refuses. No existing test asserted a returned negative diagonal
through `vcov()`; the test helper that reads the refused minimum now reads
`_vcov_matrix` (since #322 it calls `_covariance.covariance` on the model's
inputs).

## Amendment (2026-12-06, [#252](https://github.com/RMKruse/mltpy/issues/252)) — the bordered form in factored evaluation

Decided with RMKruse on 2026-12-06. The question was how the bordered
active-set form should report a variance that is exactly zero, so that
Decision 8's rule `any(diag < 0)` never refuses a value that only rounding
pushed below zero.

When an active row determines a coordinate (θ₀ through the exponential
support row, or θ₁ through θ₀ and a tied difference row), that coordinate's
variance is exactly 0. `inv(K)[:n, :n]` returns it as rounding noise on either
side of zero: on 29 of the 160 unconditional exponential fits of
`research/sandwich-refusal/exp_rounding.py` it is negative, at worst −4.0e-17.

**The identity.** Let `K = [[H, A_aᵀ], [A_a, 0]]` pass R's `solve()` test
(Decision 1). Then `A_a` has full row rank and `ZᵀHZ` is non-singular, with `Z`
an orthonormal basis of the null space of `A_a`. Write `V` for the top-left
block of `K⁻¹` and `U` for its off-diagonal block. From `A_a V = 0`,
`V = Z S Zᵀ` for a symmetric `S`. Multiplying `H V + A_aᵀ Uᵀ = I` by `Zᵀ` on
the left and by `Z` on the right gives `ZᵀHZ · S = I`. Hence

    V = Z (ZᵀHZ)⁻¹ Zᵀ

whenever the bordered form applies at all.

9. **The bordered form is evaluated in factored form.** Where `K` passes R's
   test and `ZᵀHZ = C Cᵀ` is positive definite, `V = F Fᵀ` with `F = Z C⁻ᵀ`.
   `Z` is taken from the full QR factorization of `A_aᵀ`, which needs no rank
   tolerance because `K` has already passed. Every diagonal entry is a sum
   of squares and cannot be negative in floating point, so a variance that is
   exactly zero is reported as zero or a non-negative rounding residue. This
   applies in both `"active"` and `"auglag"`, which share the bordered form.
   The selection is unchanged: the same test on `K` decides whether the
   bordered form is used, and Decisions 1–4 keep their order. For `K`, this
   amends Decision 1's last sentence: an accepted `K` is no longer inverted
   as before, but its block is the same matrix.
10. **An indefinite reduced Hessian keeps `inv(K)`.** Where `K` passes but
    `ZᵀHZ` is not positive definite, the block is still `inv(K)[:n, :n]`,
    bitwise as today. A negative diagonal entry there comes from negative
    curvature along the active set, not from rounding, and Decision 8 refuses
    it.

R's rule keeps no tolerance. The only matrix mltpy builds and R does not now
has a diagonal that keeps the true sign.

**Considered and rejected:**
- *Substituting singleton-determined coordinates* as ADR 0010 substitutes
  pins: exact zeros and bitwise unchanged elsewhere, but it catches only
  coordinates held by chains of single-coefficient rows, needs structural
  detection, and its coefficients are easily confused with fixed coefficients
  (a coefficient held by an active row is still estimated).
- *A tolerance on R's rule* or *clipping the diagonal*: rejected under the #251
  amendment and the CLAUDE.md principles.
- *This is not the null-space covariance rejected in the #240 amendment.*
  That one is a new estimator for dependent active rows, where `K` is singular
  and R's ridge applies. Here `K` is non-singular and the matrix is the same.

Evidence (`research/sandwich-refusal/factored.*`, code `61896a0`): on all 160
fits the bordered form applies, and the reduced Hessian is positive definite.
The factored form gives 0 negative diagonals (`inv(K)`: 29), differs from
`inv(K)` by at most 6.7e-15 relative, and gives θ₀ a variance between 0 and
2.4e-31. At the #240 witnesses nothing moves. The shallow truncated point
refuses through `inv(H)` under `"active"`. Its `"auglag"` bordered form has a
positive definite reduced Hessian and stays positive. Both exponential
vertices have dependent active rows, so `K` is singular and the ridge applies.
Implementation:
[The bordered active-set covariance is evaluated in factored form](https://github.com/RMKruse/mltpy/issues/254),
which unblocks
[vcov() refuses where R's vcov.mlt refuses, and every consumer inherits it](https://github.com/RMKruse/mltpy/issues/253).

**Implementation record (2026-12-06, [#254](https://github.com/RMKruse/mltpy/issues/254)).**
Decisions 9 and 10 are implemented in `model._bordered_vcov`
(`_covariance.bordered_covariance` since #322), which both modes and ADR
0010's free block reach through `_constrained_vcov_active` (since #322,
`_covariance.covariance`, with the binding rows from
`_covariance.binding_rows`);
the selection, the active rows, the zero-row drop and the test on the
congruent `K` are unchanged. `Z` comes from `scipy.linalg.qr(A_aᵀ,
mode="full")`, `C` from `np.linalg.cholesky(ZᵀHZ)`, and `Fᵀ` from a lower
triangular solve. With `m = n` independent active rows `Z` is empty and the
block is exactly zero. On the 160 fits the implementation reproduces the
prototype: no negative diagonal in either mode (`inv(K)`: 29), at most
6.7e-15 relative from `inv(K)`, θ₀'s variance in [0, 2.4e-31]
(`research/sandwich-refusal/implemented.*`). A pinned witness (seed 35,
n = 50, order 6, θ₆ fixed) rounds negative under `inv(K)` on the free block
and is non-negative now. One existing test asserted the unpinned `"auglag"`
block bitwise equal to `inv(K)[:n, :n]`; Decision 9 changes that evaluation
on purpose, so it now asserts the same matrix to rounding.

## Amendment (2026-12-07, [#260](https://github.com/RMKruse/mltpy/issues/260)) — the profile bracket seed does not need the covariance

Decided with RMKruse on 2026-12-07. The question was whether profile
`confint()` should still return a likelihood-ratio interval at a fit whose
`vcov()` is refused, and what seeds its bracket there.

Until now the profile bracket started at `θ̂_j ± 3·se_j` with `se` from
`vcov()`, so the profile inherited Decision 8's refusal. On the scaled
exponential vertex, which all three solvers verify, it raised before any
refit. Where `vcov()` returns R's ridge (Decision 2), the "SE" is about
1/√1e-6 ≈ 1000 times the regulariser's scale, not the likelihood's. On the
unscaled vertex (SEs 378 and 1000) the first lower bracket points of θ₁–θ₆
land near −1130, past the support floor, and those sides come back `nan` on
every solver. R behaves the same way, for an incidental reason:
`tram::profile.tram` takes its step from `sqrt(diag(vcov(fitted)))`, so it
stops where `vcov.mlt` stops and steps by the ridge where `vcov.mlt` returns
it. R gives no reference here. Its own fits of these designs end at logLik
−Inf, and `profile.tram` profiles only `coef(tram)`.

11. **Profile intervals do not inherit the refusal.** A profile interval is
    the likelihood-ratio set, `2(ℓ̂ − ℓ_p(v)) ≤ χ²₁`, which needs no positive
    definite Hessian. The SE only decides where the bracket search starts.
    The profile bracket seed is therefore the one place in Decision 8's
    consumer list that does not inherit the refusal. Standard errors, Wald
    `confint()`, the sandwich, `wald_test()` and `confband()` keep refusing.
    Refits, their verification gate, "better solution found" and ADR 0010's
    bracket ends are unchanged. This is an intentional divergence from
    `tram::profile.tram`. At such points (a vertex held by active rows with
    an indefinite or singular Hessian), the χ²₁ calibration is only nominal,
    as at ADR 0010's feasible-range ends. The `confint()` docstring says so,
    and no warning is emitted.
12. **The seed where `vcov()` is refused or ridge-regularised** is
    1e-4·max(1, |θ̂_j|) on both sides, with the existing doublings. This is
    ADR 0010 Decision 11's zero-SE seed, so there is one rule. It starts
    small and only grows, so it never puts a first bracket point far
    outside the likelihood's scale. Every fit whose `vcov()` is `inv(H)` or
    the active-set form keeps its SE seed bit for bit. The seed never reads
    `_vcov_matrix` (since #322 only `_vcov` calls `_covariance.covariance`). It learns that the matrix was refused or ridged from
    `_vcov` through a specific signal, not a broad `except RuntimeError`.
    Because the profile does not use the ridge, it no longer emits the ridge
    warning.

**Considered and rejected:**
- *Refusing, as R does.* That carries over an implementation detail of
  `profile.tram`'s step size, not a statistical judgement. mltpy's profile
  already differs from R's: it finds roots with brentq instead of
  interpolating a spline over steps, and it profiles basis coefficients.
- *1/√H_jj, falling back to the small seed where H_jj ≤ 0.* It needs about
  40% fewer refits on the witnesses (149–163 against 263–285). But at the
  vertex H_jj of β is exactly 0, and a tiny positive H_jj just off the vertex
  would give a seed near 1e10, the ridge's overshoot again, unless a further
  cap is added.
- *Keeping the ridge SE as the seed* and relying on ADR 0010's feasible-range
  clipping. That leaves coefficients with an unbounded range (β) stepping
  1000 at a time.
- *Replacing the seed on every fit.* It moves every profile interval within
  brentq's xtol for no gain.

Evidence (`research/profile-refused-seed/`, code `aa612b5`, numpy 2.5.4,
scipy 1.18.1): the #240 exponential vertex witnesses (n = 1000, order 6,
offset 0.2), unscaled and scaled, on auglag, SLSQP and trust-constr, with
every coefficient profiled under today's seed, the small seed and 1/√H_jj.
With the small seed, every coefficient except θ₀ gets a finite interval on
every solver, scaled and unscaled. Across solvers they agree to 1.8e-9. The
small seed and 1/√H_jj agree to 2.0e-7 (xtol 1e-6), and on the unscaled vertex
the small seed agrees with today's finite sides to 1.8e-7. θ₀ stays `nan`: its
lower side is past the support floor, and its pinned refit at the floor is
`inconclusive` because the floor then forces β = 0. Both are ADR 0010
Decisions 10–11, which come first. The ticket's shallow truncated point is
stale: since ADR 0013 no default fit reaches it. Implementation:
[Profile intervals where vcov() is refused or ridge-regularised](https://github.com/RMKruse/mltpy/issues/266).

**Implementation record (2026-12-07, [#266](https://github.com/RMKruse/mltpy/issues/266)).**
Decisions 11–12 are implemented in `model._profile_seed_se`. It calls
`_vcov("active", refuse_ridge=True)` and catches exactly two signals:
`_VcovRefusedError`, the `RuntimeError` subclass `_vcov` now raises for
Decision 8's refusal, and `_VcovRidgedError`, which `_vcov` raises in place
of R's ridge warning only under `refuse_ridge=True`. Either one gives the
small seed. Every other error propagates. To report the ridge, `_vcov_mlt_ridge`
returns R's warning text (since #322 `_covariance.covariance` carries it in
`Covariance.ridge_message`) and `_vcov` emits it, at the same stack level as
before, so `vcov()` and every other consumer still warn. Where the seed is
the covariance's, it is `sqrt(diag(V))` from the same `_vcov`, bit for bit
`standard_errors()`. Since the seed is positive, ADR 0010 Decision 11's
zero-SE rules (the far side only, θ̂_j within the tolerance counting as on
an end) do not apply to it.

At `42ca21d` the unscaled vertex already had finite intervals on every
coefficient: #262's feasible range clips the ridge SE's overshoot onto the
floor. The change there removes the ridge warning from the profile call and
moves the intervals by at most 2.6e-7. On the scaled vertex θ₁–θ₆, both β
and γ get finite intervals on every solver, agreeing to 1.8e-9. θ₀ there
stays an inner-fit failure. The scaled support rows are nonlinear, so ADR
0010 Decisions 10–11 give θ₀ no feasible-range end, and pinned on the floor
it forces β and γ to 0, an `inconclusive` refit. The acceptance criterion
"θ₀ finite on both witnesses" was amended with RMKruse on 2026-12-07 to the
unscaled witness; whether the scaled rows should get an end is a separate
decision *(since taken: ADR 0010, Decision 12, gives θ₀ an end there)*. On the profile calls of the inference test files (151 calls),
every call whose `vcov()` is neither refused nor ridged returns the same
intervals bit for bit. Evidence: `research/profile-refused-seed/`
(implementation section).

## Amendment (2026-12-10, [#276](https://github.com/RMKruse/mltpy/issues/276)) — a warning on Laplace kink fits

Decided with RMKruse.

13. **Laplace kink fits warn.** On a fit with base distribution `laplace` and a
    positive-weight exact row, `vcov()` and every consumer of the covariance
    (`standard_errors()`, Wald `confint()`, `sandwich_vcov()`, `sandwich_se()`,
    `wald_test()`, `confband()`) emit one `UserWarning` per call. It says that
    the Hessian omits the exact rows' `|h|` terms, so the standard errors are
    not valid, and it points to `confint(type="profile")`. It does not depend
    on whether the fit is verified or lies on the kink, and it comes in
    addition to R's ridge warning. The returned numbers, the refusal and the
    ridge do not change, so they stay R's. Profile `confint()` does not warn,
    because it uses the covariance only as a bracket seed.

**Why.** The exact rows' `−log f(h) = log 2 + |h|` has zero second derivative
almost everywhere, so the observed Hessian carries none of their information
about β. On exact unscaled data that leaves the ridge, with a standard error
of 1000. With censored rows the matrix can be regular and the numbers look
plausible. Nine untruncated n = 100 development fits have both quantities. The
standard errors of β are 1.9 to 5.8 times the profile interval's half-width over
1.96 on the seven regular ones, and over 4000 times on the two ridged ones.
Today the unverified-fit warning covers these fits by accident. ADR 0018 removes
it, so this warning lands first.

**Considered and rejected:**
- *Refusing.* That departs from R, which returns the numbers.
- *A score-based covariance, `(Σ sᵢsᵢᵀ)⁻¹`.* It is a new estimator and needs its
  own decision. It is outside the optimizer-correctness umbrella.
- *Silence.* The numbers are wrong on verified fits too.

Evidence: `research/kink-library-gate/`. Implementation: [Warn that vcov() is
not valid on Laplace fits with exact rows](https://github.com/RMKruse/mltpy/issues/278).

**Implementation record (2026-12-10, [#278](https://github.com/RMKruse/mltpy/issues/278)).**
Decision 13 is implemented in `model._warn_if_laplace_kink_fit`. Each of the
seven entry points calls it once, right after the unverified-fit warning and
before the covariance is built, so it also precedes a refusal. Calls between
the entry points go through the private implementations and stay silent, and
the stack level names the caller. The condition is the glossary's *Laplace
kink fit*. `_kink.positive_exact_rows` now defines its rows once, for the
warning, the kink-aware polish and the library gate. The condition does not
ask whether a row is movable, so a fit whose pins make every exact row
constant warns too. On an `InteractionBasis` model the text says that profile
`confint()` does not support such models, instead of recommending it. The tram
and `Polr` summaries need no rule, because none of them offers a Laplace base.
Returned values, refusals and ridge warnings are bit for bit those of
`85b274e` on 12 Laplace kink fits (shift, mixed right-censored, scaled and
interaction designs on every solver), over every entry point and `regularize`
mode.
