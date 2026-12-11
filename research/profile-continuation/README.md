# Continuation in profile intervals (#281)

Evidence for the decision not to start profile refits from the nearest solved
refit as well (ADR 0019, amendment of 2026-12-11). Library code `40c9a57`, numpy
2.5.4, SciPy 1.18.1, `OMP_NUM_THREADS=1`, `random_state=0`.

| File | Shows |
|---|---|
| `measure.py` | Every interval side today and with continuation, with the jump check on. Each finite endpoint is refitted with auglag from 10 starts plus the solutions found on that side; `f_ref` is the likelihood ratio minus its critical value there. |
| `tabulate.py` | Totals per solver, and "on jump only", which follows from the two variants. Output in `results/table.txt`. |

Groups of fits, each with auglag, SLSQP and trust-constr:

- `L100`: the four truncated Laplace designs at n = 100 of `research/profile-basin-jump/`.
- `L40`: six heavily truncated Laplace fits at n = 40.
- `other`: three such fits for each of the normal, logistic, minimum and maximum
  extreme value bases.
- `scaled`: untruncated fits with a scaling term, n = 60, two each for the
  normal, logistic and Laplace bases. Their likelihood is not convex either.

`f_ref` near 0 means the endpoint agrees with the search. `f_ref < -0.1` means
the search finds a better maximum there, so the endpoint is short of the
interval over all maxima. The search can miss a maximum, so these counts are
lower bounds.

`other` on trust-constr holds 120 of 144 sides: the run stopped at the SciPy
`ValueError` of #282.
