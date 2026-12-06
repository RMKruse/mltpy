# vcov at verified fits with an indefinite or singular Hessian (#240)

Evidence for the ADR 0014 amendment of 2026-12-06. Code `9488313`, numpy
2.5.4, scipy 1.18.1, R 4.6.1 with `mlt` 1.8.4. Each script takes this
directory as its single argument; run the Python scripts first (they write
the data and θ̂ that the R scripts read).

```bash
.venv/bin/python research/vcov-indefinite-hessian/py_trunc.py research/vcov-indefinite-hessian
.venv/bin/python research/vcov-indefinite-hessian/py_exp.py research/vcov-indefinite-hessian > research/vcov-indefinite-hessian/py_exp.out
Rscript research/vcov-indefinite-hessian/r_trunc.R research/vcov-indefinite-hessian > research/vcov-indefinite-hessian/r_trunc.out
Rscript research/vcov-indefinite-hessian/r_exp.R research/vcov-indefinite-hessian > research/vcov-indefinite-hessian/r_exp.out
```

- `py_trunc.py`: the ticket's truncated witness under auglag, SLSQP and
  trust-constr; θ̂, Hessian eigenvalues and `vcov()` diagonals for
  `"active"` and `"auglag"` (`py_trunc.json`).
- `py_exp.py`: the exponential vertex witness from the ticket comment
  (n = 1000, order 6, offset 0.2), unscaled and scaled, same outputs
  (`py_exp.json`, `py_exp.out`).
- `r_trunc.R`, `r_exp.R`: R's `Hessian()` and `vcov()` at mltpy's θ̂ (β sign
  flipped), and R's own `mlt()` fit.

## Findings

- R `vcov.mlt` is `solve(H)`, then the ridge, and stops on a refused ridge or
  a negative diagonal. It has no active-set branch.
- Truncated witness: since the data-driven start (`9488313`) all three solvers
  verify θ̂ = (−4.164, −0.185 ×3, 4.411) with a positive definite Hessian.
  R's own fit reaches the same point, and R's `vcov` equals mltpy's default to
  the printed digits. At the ticket's shallow point R refuses ("Hessian is not
  invertible").
- Exponential unscaled: R at mltpy's θ̂ returns the same ridge (142857 per
  basis coefficient, 1e6 per β). Scaled: R refuses. R's own fits end at
  logLik −Inf.
- `regularize="auglag"` gives a nonnegative diagonal only at the shallow
  truncated point; on the scaled exponential vertex its bordered matrix is
  singular and it returns the same ridge.

SLSQP's exponential-witness variances differ between runs in the fourth
decimal (of 142857); the ridge sets them, and no finding depends on it.
