# Independent likelihood oracle references

`likelihood_oracle_r.json` contains selected **R outputs**, with their original
plain-array inputs, from the likelihood mathematics audit and its corpus
extension. The JSON records the source hashes, issue-resolution links and R
package versions. Nothing loads `research/` at test time.

Extraction from the historical `results.json` / `r_results.json` pairs:

- Shift: all six links' exact-data cases, with and without scaling, plus normal
  right, left, interval and left-truncated cases without scaling (16 records).
- Interaction: normal/Bernstein and logistic/one-hot, with and without scaling;
  min-EV/Bernstein and max-EV/one-hot with scaling (6 records).
- Polr: all three links at K = 3 and 5, at the true parameter (6 records).

Inputs retain the original parameter vector, observations, design matrices,
offsets and weights. Expected values retain only R's transformation, logLik,
`colSums(estfun)` and interaction permutation. In these R objects, `estfun`
contains **NLL-gradient rows**, as documented in the audit's `analyse.py`.
The interaction map is row-major Python Theta to y-fastest R Theta; Polr
negates beta. R's transformation excludes the offset; logLik includes it.

Scaled R Hessians (R1) and ordinal upper-tail R records (R2) are deliberately
excluded: they are invalid references. The independent oracle is calibrated
against closed-form normal Hessians, rational Bernstein arithmetic and
quadrature instead. Its derivative calibration applies on smooth branches;
it does not certify Laplace kinks or the exponential support boundary.

Run `pytest tests/test_likelihood_oracle.py`. The Hessian grid is marked `slow`
and can be excluded with `-m 'not slow'`. The retained normal upper-tail interval and exact h=40.5 witnesses now pass
without xfail markers after #193 and #194. They remain regression tests against
the calibrated oracle; the exact witness also matches the valid R evaluation.