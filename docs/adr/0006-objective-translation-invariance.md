# ADR 0006 — Objective translation invariance

**Date:** 2026-11-06

**Status:** Accepted

**Contract:** [Choose a scale-invariant convergence, feasibility and selection contract](https://github.com/RMKruse/mltpy/issues/179#issuecomment-6584196606), sections 1 and 6

**Implementation:** [Translation-invariant stall acceptance and invalid-trial penalty](https://github.com/RMKruse/mltpy/issues/202)

ADR 0004's `theta_tol^(2/3) * (1 + abs(f))` stall tolerance can declare the
same nonstationary point converged merely because a constant was added to the
objective. Its `1 + abs(start NLL)` invalid-trial scale also changes the
numerical problem under translation. These policies are superseded here.

All fit solvers evaluate `F = NLL / W` minus its first valid evaluation.
The anchor remains fixed across restarts and polishing; gradients and Hessians
remain those of `F`. An invalid trial returns the fixed finite `1e10` recovery
signal with the existing monotonicity-violation gradient, and never sets the
anchor. This also covers an undefined initial point, such as a zero derivative
created by a pin. Original-weight, uncentered likelihoods still score candidates,
polished points and reported results. A finite penalty is never a likelihood.

Standalone auglag also centers the objective used by its inner solver at its
first finite evaluation of each inner solve, preventing L-BFGS-B's relative
function tolerance from
depending on an objective constant. Its result retains the caller's objective
value. PHR penalty parameters and trust-constr barrier options remain independent
of objective values. Fit-scoped L-BFGS-B defaults use `ftol=0`: the former
`1e-15` relative-function exit caused multiplier and support-feasibility
regressions after centering. The gradient tolerance and iteration budget are
unchanged. Explicit auglag options and standalone defaults remain unchanged.
No solver or constraint is added.

The auglag stall exit retains its existing constraint projection, feasibility
test and parameter-step test. Projected stationarity must be at most the
absolute `1e-6` in solver objective units; the duality gap must be at most
`min(1e-6, outer_tol)`. Using `outer_tol` for the gap retains fitted-value
accuracy when a positive-slack row still carries PHR force. The former
objective-dependent factor is removed, without a new literature attribution.
A stall above either tolerance returns nonconvergence.
The solver-independent final convergence gate remains separate work; passing
this internal stall test alone is not an independent certificate. *(Since
delivered: [#203](https://github.com/RMKruse/mltpy/issues/203), extended by ADR 0015 and ADR 0018.)*

Stricter stall classifications, additional restarts and different returned
parameters are intentional compatibility changes. R stopping flags are not a
correctness reference; equivalent valid fitted-value comparisons retain their
tolerances. Translation invariance is limited to representable objective
differences: centering cannot recover precision already lost inside a supplied
objective. The recovery constant is a line-search signal, not a bound on every
possible valid objective value; true-likelihood candidate validation remains
necessary.

The right-censored exponential shift/scale reference now passes the independent
checker, and the exponential-offset start-sensitivity fixture passes all eleven
starts. The exponential interaction fixture passes the numerical residual gates
but remains independently inconclusive because its active rows are rank
deficient. *(It verifies under MFCQ since ADR 0015.)* These results do not waive independent acceptance or complete the
separate final-verification work.

Regression coverage exercises positive and negative constants, including the
audit's false-stall scale, smooth stationary and nonstationary points, invalid
trials before and after anchoring, every fit backend, shift/interaction/scaling
and pinned routes, candidate ordering, and uniform weight scaling.
