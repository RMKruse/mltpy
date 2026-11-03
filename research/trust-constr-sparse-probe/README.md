# trust-constr sparse support-row probe

Decision input for [Choose the trust-constr resource contract for exponential support rows](https://github.com/RMKruse/mltpy/issues/185), part of [Audit optimizer correctness, R parity, and performance](https://github.com/RMKruse/mltpy/issues/168).

**Status:** these are unpinned single-run probes. They are inputs to a decision and are **not audit evidence**. They do not use the audit harness, the independent validity gates, the external RSS monitor or seeds 0–2. RSS is the process's own `ru_maxrss` high-water mark. No production code was changed. The sparse mode monkeypatches `mltpy.optimizer._scipy_options` inside the probe process only.

## Question probed

The [mandatory solver corpus](https://github.com/RMKruse/mltpy/blob/234c94490e641968b80bff9075b2d7be6b34e6f7/research/solver-mandatory-corpus/README.md) traced the n = 10,000 trust-constr memory failures to the dense branch of SciPy's `BarrierSubproblem._compute_jacobian`, which builds `np.diag(s)` with m² entries. The same SciPy 1.18.1 method has a sparse branch. It takes that branch when any constraint Jacobian is sparse, and `options={"sparse_jacobian": True}` forces it. mltpy currently passes dense `LinearConstraint`s: the support rows in `build_constraints` (`src/mltpy/constraints.py`) and `A_ineq` in the interaction path (`src/mltpy/optimizer.py`). The probe asks whether forcing the sparse branch keeps the same solution and removes the quadratic growth.

## Environment

- Code: `v0.6.0` at `4a8ba3365b21a0f5596b10bb02473ba93abcfd60`, `src/` unmodified.
- Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1. scikit-sparse is not installed, so SciPy's sparse default factorization is `AugmentedSystem`.
- Apple M5 Pro (arm64), 24 GiB, macOS 26.6.2.
- Data: `numpy.random.default_rng(0)`. Default `OptimizerConfig` except `solver`.

## Scripts

- [probe.py](probe.py): `mode n [solver]`. Exponential shift: `MLT(order=6)`, X ~ N(0, I₃), so 10,000 linear support rows at n = 10,000.
- [probe_int.py](probe_int.py): `mode n solver`. Exponential `InteractionBasis(Bernstein(4) ⊗ Bernstein(2))`, x ~ U(−1, 1), exact data.
- [probe_scaled.py](probe_scaled.py): `mode n solver`. Exponential shift + scaling, X ~ N(0, I₂), x_s ~ N(0, 1), so the support rows are nonlinear. Its sparse mode also pins `factorization_method="AugmentedSystem"`.

Run with the repo's environment, for example `.venv/bin/python research/trust-constr-sparse-probe/probe.py sparse 10000`.

## Results

| Path | n | Mode / solver | Time (s) | max RSS (MiB) | log-lik | converged |
|---|---:|---|---:|---:|---:|---|
| shift | 1,000 | dense trust-constr | 2.52 | 169 | −1106.96433344 | True |
| shift | 1,000 | sparse trust-constr | 0.20 | 101 | −1106.96433382 | True |
| shift | 3,000 | dense trust-constr | 100.00 | 727 | −3155.80349709 | True |
| shift | 3,000 | sparse trust-constr | 0.51 | 110 | −3155.80349618 | True |
| shift | 10,000 | sparse trust-constr | 1.30 | 148 | −10756.41339546 | True |
| shift | 10,000 | dense slsqp | 5.53 | 103 | −10755.23235567 | False (min support −1.2e-4) |
| shift | 10,000 | dense auglag | 0.38 | 101 | −10756.41339892 | True |
| shift | 100,000 | sparse trust-constr | 19.69 | 698 | −105626.96039733 | True |
| interaction | 2,000 | dense trust-constr | 49.75 | 385 | −2056.80340813 | True |
| interaction | 2,000 | sparse trust-constr | 0.65 | 105 | −2056.80339172 | True |
| interaction | 10,000 | sparse trust-constr | 3.37 | 149 | −9947.47714081 | True |
| interaction | 10,000 | dense auglag | 0.85 | 107 | −9947.48578841 | True |
| scaled | 2,000 | dense trust-constr | 789.47 | 382 | −3344.48509717 | False |
| scaled | 2,000 | sparse trust-constr | 11.95 | 109 | −3347.52037075 | False |
| scaled | 10,000 | sparse trust-constr | 17.54 | 154 | −21058.92637365 | False |
| scaled | 10,000 | dense auglag | 0.31 | 102 | −10569.63113635 | True |

Dense trust-constr at n = 10,000 was not rerun: the corpus already records it crossing 4 GiB. The first shift runs (n = 1,000 and 3,000) printed a minimum support value from a wrong parameter slice. That diagnostic is omitted, and the script now slices β correctly.

## Observations

- Sparse mode returns the same shift solution as dense mode. The likelihoods differ by at most 4e-7 in total and agree with auglag to 3.5e-9 at n = 10,000. On the interaction path, sparse is 1.6e-5 higher than dense at n = 2,000 and 8.6e-3 higher than auglag at n = 10,000. These differences are solver-tolerance effects and have not been gated.
- Memory grows linearly in sparse mode, at about 5–6 KB per support row above a roughly 100 MiB baseline (n = 10,000 → 100,000). Dense memory and time grow superlinearly: shift n = 1,000 → 3,000 takes 40× the time.
- **Scaled path:** trust-constr does not converge on nonlinear support rows in either representation. At n = 10,000 it stops far from auglag's point, while reporting the failure truthfully. Sparse mode fixes the resource cost but not the convergence. This is a separate convergence question.
- Exact redundancy reduction is not an alternative (analytical note, not probed). A linear support row is redundant exactly when its point is not a vertex of the lower convex hull of `{(x_i, offset_i)}`, so there is no worst-case bound. Under a Bernstein x-basis every distinct x_i lies on an affine moment curve and is therefore a hull vertex.
