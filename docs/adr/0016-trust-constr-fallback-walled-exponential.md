# ADR 0016 — trust-constr fallback for walled exponential auglag fits

**Date:** 2026-12-06

**Status:** Accepted

**Contract:** the resolution of [auglag misses the MLE on high-order exponential interval designs](https://github.com/RMKruse/mltpy/issues/248), decided with RMKruse on 2026-12-06, on the evidence of `research/auglag-exp-interval-fallback/`

**Implementation:** [auglag misses the MLE on high-order exponential interval designs](https://github.com/RMKruse/mltpy/issues/248)

## Context

auglag, the default solver, returned an unaccepted point on 24 of the 432
designs of #211's pre-registered grid (`research/trust-constr-start-remeasure/`),
up to 1.12 mean NLL above the point trust-constr certifies. All 24 are
exponential fits with interval rows `[0.9·y, 1.1·y]`: 23 at order 20, one at
order 10; 13 unscaled, 11 scaled. Every one reported `converged=False`, so
reporting was truthful, but the default solver missed the MLE, on the
unscaled designs of a convex problem.

**Mechanism.** On the witness (order 20, one shift column, constant offset
−0.5, n = 1,000, seed 0) auglag never leaves its start:

- The linear start puts every support row `h(a | x_i) + offset_i ≥ 0`
  (ADR 0005) on its bound. At order 20 `h` is nearly flat near `a = 0`, and
  the smallest interval ends at `y = 0.0028`, so `h(u_i | x_i) + offset_i`
  is only 2.6e-4 there.
- A both-finite interval row has `log P = −inf` once `h(u | x) ≤ 0`, R's
  `pexp` (ADR 0005, #164 amendment). The likelihood's domain therefore ends
  2.6e-4 (in `h`) past the support rows. A left-censored row has the same
  wall: its `log F(h_u)` is undefined for `h_u < 0`.
- PHR keeps the support rows soft, and at `μ = 0` they exert no force. The
  NLL's gradient pushes `θ_b[0]` down, so the first trial of the inner
  L-BFGS-B crosses the rows into the −∞ region, where the objective returns
  the finite infeasibility penalty with a zero gradient. More–Thuente
  interpolation against that point proposes `1e-10` steps and shrinks its
  bracket by about ⅔ per two evaluations; it exhausts `maxls = 20` with
  `nit = 0`, `ABNORMAL`.
- The outer loop repeats the identical solve and reports the stall. Every
  failure retry starts from a perturbation projected back onto the same
  rows and fails the same way.

ADR 0005's #164 amendment recorded the same mechanism on zero-offset designs
("Finding, not changed here") and left it to a follow-up. It rejected the
remedy that would remove the wall, a smooth blend below the support, because
it rewards the infeasible side.

**R.** R `mlt` has no support rows (ADR 0005), so its fit solves a different
problem and ends below mltpy's optimum with `h(a | x) < 0`. Two facts carry
over (mlt 1.8.4, alabama 2025.1.0):

- From mltpy's linear start, R's own auglag also stalls, 1.41 mean NLL off
  on the order-10 and order-3 witnesses.
- With mltpy's support rows written out for `alabama::auglag` (BFGS inner,
  plain backtracking), R reaches trust-constr's point within 2.3e-3 mean
  NLL from either start (within 5e-9 at order 3).
- R's default `mltoptim()` is a chain: auglag, then spg, then nloptr when
  one fails.

**Variants on the 24 designs** (accepted by the test checker): production
auglag 0; `rho_init` 1, 10 and 100 accept 4, 10 and 8; inner `maxls = 60`
accepts 12 at six times the cost; R's data-driven start accepts 11. SLSQP
accepts 24 (worst gap 4e-13), and trust-constr accepts 24 (its 432 of 432
in #211). The failure belongs to auglag's inner solver, not to the start or
the problem.

## Decision

1. **A trust-constr solver fallback.** auglag stays the default solver and
   runs exactly as before. When the fallback's trigger holds, `optimize()`
   runs trust-constr after auglag's restart loop.

2. **Trigger.** All of:
   - `config.solver == "auglag"` and `config.solver_fallback` (new, default
     `True`);
   - the shift path: an exponential base on a Bernstein or LogBernstein
     basis, scaled or not. `OrdinalBasis` fits (their unverified fits are
     the exponential cutpoint rank veto by design, ADR 0015) and
     `InteractionBasis` fits (exact data only) are excluded;
   - a **walled row**: some positive-weight row that is both-finite
     interval-censored or left-censored, so the likelihood is −∞ or
     undefined just past the support rows;
   - auglag's restart loop, exploration starts and failure retries, yields
     no verified candidate. That includes a loop with no usable candidate,
     which would otherwise raise.

3. **The fallback is a trust-constr fit.** It runs exactly the fit
   `solver="trust-constr"` would run with the same resolved config: the same
   package start, the same `K` exploration starts, the same failure retries,
   the same seed. With an integer seed, a winning fallback's θ is
   bit-identical to that direct fit. trust-constr is interior-point, so its
   iterates never cross the support rows into the −∞ region.

4. **Selection.** The fallback's returned point competes with auglag's under
   the restart ranking: verified first, then finite and feasible, each by
   original NLL; a tie keeps auglag's. If neither solver has a usable
   candidate, `optimize()` raises `RuntimeError` naming both.

5. **Reporting.**
   - `OptimizationResult.solver` names the solver that produced θ (`None`
     when no solver ran, ADR 0010 Decision 8); the returned diagnostics are
     that solver's.
   - `search` keeps auglag's search records; `fallback_search` holds
     trust-constr's, `None` when the fallback did not run.
   - `solver_message` begins with the reason the fallback ran.
   - No new warning. A verified fit is a successful fit. When neither solver
     verifies, the usual `ConvergenceWarning` carries the message, which
     names both.

6. **Profile refits** follow the same rule: a refit is an `optimize()` call
   with the fit's config and `K = 1`.

## Considered options

- **Change auglag itself** (a backtracking inner line search like R's
  `vmmin`, or another inner method). Rejected: a new algorithm inside the
  solver, moving every auglag trajectory to fix a narrow class.
- **Tune auglag** (`rho_init`, `maxls`). Rejected on evidence: at most 12 of
  the 24 designs.
- **Start from R's data-driven start.** Rejected on evidence: 11 of 24. R's
  start for interval data needs a Turnbull NPMLE, and on some designs it is
  outside the likelihood's domain itself.
- **Fall back to SLSQP.** It accepts all 24 and is faster, but its iterates
  leave the feasible set too, so it avoids the wall by luck rather than by
  construction.
- **A fallback on every unverified auglag fit**, as R's chain does. Rejected
  for now: about 49 suite fits would change, among them Laplace kink fits
  and ordinal rank-veto fits that are unverified by design, with no evidence
  that trust-constr does better there. Widening the trigger is a separate
  decision with its own evidence.
- **No fix**, only documentation. Rejected: the default solver would keep
  missing the MLE by up to 1.12 nats per observation on a convex problem.
- **`solver="auto"`** as the default, with an explicit `"auglag"` meaning no
  fallback. Rejected: an API change for every caller, and `solver_fallback`
  gives the same control.

## Consequences

- On the 24 designs the default fit returns trust-constr's verified point.
- Fits outside the trigger, and walled fits auglag verifies, are unchanged
  bit for bit: in the suite all 34 walled Bernstein-path auglag fits verify,
  so none changes.
- A walled fit that auglag cannot verify costs auglag's attempts plus a
  trust-constr fit: at most 9.1 s in all on the 24 designs, which all verify
  at trust-constr's point. The other 408 designs of the grid never run the
  fallback, and their results are unchanged (`research/auglag-exp-interval-fallback/`).
- `solver_fallback=False` measures auglag alone.
- With a `numpy.random.Generator` as `random_state`, the fallback draws from
  the generator after auglag, so it is not the direct trust-constr fit.
- No R reference value applies: R's `mlt` has no support rows, and its
  explicit-row auglag stops short. Acceptance is the test checker's.
