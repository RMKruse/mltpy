# Sandwich and other consumers of a refused covariance (#251)

Code `7bd0622`, `.venv` Python, run from the repository root.

- `consumers.py` → `consumers.out`: at the two verified witnesses of #240
  where R `mlt::vcov.mlt` stops with "Hessian is not invertible" (the shallow
  truncated point and the scaled exponential vertex), the bread `vcov()` has
  negative diagonal entries (down to −0.21 and −1.84). `sandwich_se()` and
  `wald_test(vcov="sandwich")` return finite values; `wald_test(vcov=
  "information")` returns W < 0 with p = 1 on several coordinates (W = −65.6
  on the truncated θ₄, −1411 on the scaled vertex's θ₆); `confband()` clips
  the variance to 0 and returns a zero-width band. (The scaled vertex's
  `confband()` call errors on its missing `X`; not a finding.)
- `exp_rounding.py` → `exp_rounding.out`: 160 unconditional exponential
  default fits (seeds 0–39, n ∈ {50, 200}, order ∈ {3, 6}). On 29 the default
  `vcov()` (bordered active-set form; R would use its ridge) has one diagonal
  entry below zero, at worst −4.0e-17: the variance of θ₀, which the active
  support row pins and whose exact value is 0. Under R's rule
  `any(diag < 0)` these fits would be refused although R refuses none of them.

## The implemented factored form (#254)

Run on the #254 implementation (parent `4506389`).

- `implemented.py` → `implemented.out`: the same 160 fits. Against the
  earlier evaluation `inv(K)[:n, :n]` on the same active rows, `vcov()` has
  no negative diagonal entry in `"active"` or `"auglag"` (`inv(K)`: 29 fits
  in each), differs by at most 6.7e-15 relative, and gives θ₀ a variance
  between 0 and 2.4e-31, the numbers of the #252 prototype `factored.py`.
  `exp_rounding.py` rerun on the same code reports 0 negative-diagonal fits
  in both modes.

## The refusal in `vcov()` (#253)

Run on the #253 implementation (parent `b840f42`).

- `refusal_corpus.py` → `refusal_corpus.out`: the same 160 fits. Public
  `vcov()` returns in `"active"` and `"auglag"` on all 160 (no refusal);
  `None` raises its existing singular-Hessian error on all 160, as before.
  `sandwich_se()` returns on all 160; `wald_test(np.eye(p))` raises "R V Rᵀ
  is singular" where θ₀'s variance is 0, as before. `confband()` without the
  `Var(η)` clip gives no non-finite band in 800 calls (every `what`, 201 grid
  points), and the smallest `trafo` variance is exactly 0 (at y = 0, where
  `B(0) = e₀`). During development the same run with an assertion on
  `Var(η) < 0` inside `confband()`, and the full test suite, never fired.
- `consumers.py` reads the matrix through `_vcov`, which now raises at both
  witnesses; its findings are the regression tests in
  `tests/test_vcov.py::TestConsumersInheritRefusal`.
