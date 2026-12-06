Environment: `{"commit": "bc043844ea98537ce7d37452fefad8b46fb8e05f", "dirty_src": false, "mltpy_file": "/Users/entropy/Git/mltpy/.claude/worktrees/issue-255-ia-tc-hessian/src/mltpy/__init__.py", "python": "3.13.13", "numpy": "2.5.4", "scipy": "1.18.1", "platform": "macOS-26.6.2-arm64-arm-64bit-Mach-O", "machine": "arm64", "threads": {"VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1"}, "random_state": 0}`

192 configurations, 576 fits.

## Library verdict / test-checker acceptance (per base, 32 configurations each)

| base | route | raised | verified | unverified (rejected/inconclusive) | checker accepted | strict acc. | convex cert. | MFCQ cert. |
|---|---|---|---|---|---|---|---|---|
| cauchy | bfgs | 0 | 32 | – | 32 | 32 | 0 | 32 |
| cauchy | hess | 0 | 32 | – | 32 | 32 | 0 | 32 |
| cauchy | auglag | 0 | 32 | – | 32 | 32 | 0 | 32 |
| laplace | bfgs | 0 | 0 | {'rejected': 32} | 0 | 0 | 0 | 0 |
| laplace | hess | 0 | 0 | {'rejected': 32} | 0 | 0 | 0 | 0 |
| laplace | auglag | 0 | 0 | {'inconclusive': 14, 'rejected': 18} | 0 | 0 | 0 | 0 |
| logistic | bfgs | 0 | 32 | – | 32 | 32 | 0 | 32 |
| logistic | hess | 0 | 32 | – | 32 | 32 | 0 | 32 |
| logistic | auglag | 0 | 32 | – | 32 | 32 | 0 | 32 |
| max_extreme_value | bfgs | 0 | 30 | {'rejected': 2} | 30 | 30 | 0 | 30 |
| max_extreme_value | hess | 0 | 31 | {'rejected': 1} | 31 | 31 | 0 | 31 |
| max_extreme_value | auglag | 0 | 32 | – | 32 | 32 | 0 | 32 |
| min_extreme_value | bfgs | 0 | 32 | – | 32 | 32 | 0 | 32 |
| min_extreme_value | hess | 0 | 32 | – | 32 | 32 | 0 | 32 |
| min_extreme_value | auglag | 0 | 32 | – | 32 | 32 | 0 | 32 |
| normal | bfgs | 0 | 32 | – | 32 | 32 | 0 | 32 |
| normal | hess | 0 | 32 | – | 32 | 32 | 0 | 32 |
| normal | auglag | 0 | 32 | – | 32 | 32 | 0 | 32 |

## Transitions BFGS → Hessian

Library verdict: rejected→rejected: 33, rejected→verified: 1, verified→verified: 158

Checker accepted: False→False: 33, False→True: 1, True→True: 158

## F against the best verified F of the three routes

Counted per configuration where at least one route verified. Gap = F_route − F_best on the mean-weight scale; > 0.0001 is a distinct (worse) objective.

| route | verified, gap ≤ 1e-9 | 1e-9 < gap ≤ 1e-4 | gap > 1e-4 | not verified | max gap (verified) |
|---|---|---|---|---|---|
| bfgs | 158 | 0 | 0 | 2 | 1.77e-10 |
| hess | 159 | 0 | 0 | 1 | 1.71e-10 |
| auglag | 160 | 0 | 0 | 0 | 6.66e-16 |

Hessian − BFGS per configuration where both verified: 
n = 158, min -1.35e-10, max 2.63e-11, hess lower by > 1e-9 in 0, higher by > 1e-9 in 0.

## Laplace (no route verifies): F relative to the lowest F of the three routes

| route | lowest (≤ 1e-9) | gap ≤ 1e-6 | gap > 1e-6 | median gap | max gap | median time (s) |
|---|---|---|---|---|---|---|
| bfgs | 15 | 4 | 13 | 2.13e-08 | 3.72e-03 | 1.20 |
| hess | 4 | 1 | 27 | 1.94e-03 | 2.13e-02 | 1.38 |
| auglag | 18 | 11 | 3 | 0.00e+00 | 5.71e-04 | 0.77 |

## trust-constr attempts

| route | attempts | exact Hessian | BFGS (start NLL undefined) | status 0 (maxiter) | 1 (gtol) | 2 (xtol) | 4 | raised | fits with restarts | mean restarts |
|---|---|---|---|---|---|---|---|---|---|---|
| bfgs | 302 | 0 | 0 | 66 | 60 | 176 | 0 | 0 | 38 | 0.57 |
| hess | 291 | 291 | 0 | 103 | 58 | 130 | 0 | 0 | 33 | 0.52 |

Same, smooth bases only (Laplace excluded):

| route | attempts | status 0 | 1 | 2 | 4 | fits with restarts |
|---|---|---|---|---|---|---|
| bfgs | 174 | 16 | 60 | 98 | 0 | 6 |
| hess | 163 | 4 | 58 | 101 | 0 | 1 |

## SLSQP refinement (≤ 1000 rows)

Refinement calls include rows > 1000, where it returns at once. "Accepted" means the refinement's point replaced trust-constr's; "moved" that it differs by > 1e-12.

| route | bases | calls | accepted | moved | max |Δθ| | ΔNLL range (moved) | moved by > 1e-6 |
|---|---|---|---|---|---|---|---|
| bfgs | smooth | 174 | 158 | 149 | 1.06e-04 | -6.08e-05 … -4.32e-10 | 46 |
| bfgs | laplace | 128 | 78 | 78 | 2.30e+01 | -4.61e+00 … -1.22e-02 | 78 |
| hess | smooth | 163 | 159 | 126 | 7.34e-05 | -3.70e-05 … -1.48e-10 | 30 |
| hess | laplace | 128 | 29 | 29 | 2.39e+01 | -1.75e+01 … -2.36e-01 | 29 |

## Fits above 1000 rows (no SLSQP refinement): ADR 0008 polish from the returned θ

A converged polish that lowers F means the returned point was off its active set (barrier- or stop-biased).

| route | fits (smooth bases) | polish converged | ΔF > 1e-12 | max ΔF | max |Δθ| |
|---|---|---|---|---|---|
| bfgs | 60 | 60 | 10 | 4.25e-10 | 4.36e-03 |
| hess | 60 | 60 | 7 | 1.71e-10 | 3.62e-03 |

Minimum monotonicity slack of the returned point, fits above 1000 rows (smooth bases):

- bfgs: min -5.55e-17, median 0.00e+00
- hess: min -6.94e-18, median 0.00e+00
- auglag: min -8.88e-16, median 0.00e+00

## Fit time (s, one timed fit per configuration, warm process)

| cell (oy×ox, n) | bases | BFGS median | Hessian median | auglag median | median ratio BFGS/Hessian |
|---|---|---|---|---|---|
| 3×1, 250 | smooth | 0.024 | 0.012 | 0.013 | 2.31 |
| 3×1, 250 | laplace | 0.744 | 0.516 | 0.169 | 1.50 |
| 3×1, 1000 | smooth | 0.031 | 0.014 | 0.019 | 1.94 |
| 3×1, 1000 | laplace | 0.652 | 1.030 | 0.202 | 0.66 |
| 3×1, 4000 | smooth | 0.035 | 0.019 | 0.039 | 1.85 |
| 3×1, 4000 | laplace | 0.681 | 1.728 | 0.535 | 0.41 |
| 4×2, 1000 | smooth | 0.070 | 0.033 | 0.057 | 2.44 |
| 4×2, 1000 | laplace | 1.057 | 1.296 | 0.583 | 0.79 |
| 6×3, 250 | smooth | 0.142 | 0.048 | 0.083 | 2.95 |
| 6×3, 250 | laplace | 1.350 | 1.182 | 0.944 | 1.14 |
| 6×3, 1000 | smooth | 0.186 | 0.055 | 0.139 | 3.31 |
| 6×3, 1000 | laplace | 1.440 | 1.580 | 1.197 | 0.96 |
| 6×3, 2000 | smooth | 0.205 | 0.055 | 0.186 | 3.45 |
| 6×3, 2000 | laplace | 1.636 | 1.847 | 1.774 | 0.88 |
| 6×3, 10000 | smooth | 0.515 | 0.343 | 0.708 | 2.04 |
| 6×3, 10000 | laplace | 2.723 | 3.850 | 5.070 | 0.69 |

## Configurations where BFGS and Hessian differ in verdict, acceptance or F > 1e-6

- (3, 1, 1000, False, False, 'laplace'): bfgs rejected acc=False F=1.438205231997335; hess rejected acc=False F=1.4387967203681706; auglag F=1.4382052479194312 rejected
- (3, 1, 1000, True, False, 'laplace'): bfgs rejected acc=False F=1.4364960392630828; hess rejected acc=False F=1.4369644918109192; auglag F=1.4364960517667746 rejected
- (3, 1, 250, False, True, 'laplace'): bfgs rejected acc=False F=1.4085203185083786; hess rejected acc=False F=1.4233732272174493; auglag F=1.4085203227751806 inconclusive
- (3, 1, 4000, False, False, 'laplace'): bfgs rejected acc=False F=1.447297106141787; hess rejected acc=False F=1.4474465082489734; auglag F=1.447297105800188 rejected
- (3, 1, 4000, False, True, 'laplace'): bfgs rejected acc=False F=1.457682226446157; hess rejected acc=False F=1.4578906328010848; auglag F=1.4576822278129147 rejected
- (3, 1, 4000, True, False, 'laplace'): bfgs rejected acc=False F=1.4471727150459595; hess rejected acc=False F=1.4473272496382663; auglag F=1.447172715017185 inconclusive
- (3, 1, 4000, True, True, 'laplace'): bfgs rejected acc=False F=1.4575298718338305; hess rejected acc=False F=1.4577771235680708; auglag F=1.4575298754716242 rejected
- (4, 2, 1000, False, False, 'laplace'): bfgs rejected acc=False F=1.4191481572921476; hess rejected acc=False F=1.4192821916194498; auglag F=1.4191481337151763 rejected
- (4, 2, 1000, False, True, 'laplace'): bfgs rejected acc=False F=1.3941090070784163; hess rejected acc=False F=1.3966543787985461; auglag F=1.394109184069491 inconclusive
- (4, 2, 1000, True, False, 'laplace'): bfgs rejected acc=False F=1.417133702717315; hess rejected acc=False F=1.4180620365212686; auglag F=1.4171337570823361 rejected
- (4, 2, 1000, True, True, 'laplace'): bfgs rejected acc=False F=1.3911249304660982; hess rejected acc=False F=1.3937565615648067; auglag F=1.391125087666261 rejected
- (6, 3, 1000, False, False, 'laplace'): bfgs rejected acc=False F=1.4087350496647897; hess rejected acc=False F=1.418042204455829; auglag F=1.4085354010964777 rejected
- (6, 3, 1000, False, True, 'laplace'): bfgs rejected acc=False F=1.382325447063988; hess rejected acc=False F=1.393505052968945; auglag F=1.3823862329013574 inconclusive
- (6, 3, 1000, True, False, 'laplace'): bfgs rejected acc=False F=1.4059212933802436; hess rejected acc=False F=1.4137770771444524; auglag F=1.4057836751488795 rejected
- (6, 3, 1000, True, True, 'laplace'): bfgs rejected acc=False F=1.3785369305506943; hess rejected acc=False F=1.3951090983229455; auglag F=1.3785922251280625 rejected
- (6, 3, 10000, False, False, 'laplace'): bfgs rejected acc=False F=1.425195236878481; hess rejected acc=False F=1.4271543506243993; auglag F=1.4251929467636806 rejected
- (6, 3, 10000, False, False, 'max_extreme_value'): bfgs rejected acc=False F=1.42044900401977; hess verified acc=True F=1.4204490035946056; auglag F=1.4204490035943815 verified
- (6, 3, 10000, False, True, 'laplace'): bfgs rejected acc=False F=1.4294901434145535; hess rejected acc=False F=1.431389451013486; auglag F=1.429477699780515 rejected
- (6, 3, 10000, True, False, 'laplace'): bfgs rejected acc=False F=1.4251957633896228; hess rejected acc=False F=1.4277461910014944; auglag F=1.4251863941949756 rejected
- (6, 3, 10000, True, True, 'laplace'): bfgs rejected acc=False F=1.4294670304333337; hess rejected acc=False F=1.4324651565641178; auglag F=1.4294651311251814 rejected
- (6, 3, 2000, False, False, 'laplace'): bfgs rejected acc=False F=1.4154839491366167; hess rejected acc=False F=1.4221949292400489; auglag F=1.4154702409289313 rejected
- (6, 3, 2000, False, True, 'laplace'): bfgs rejected acc=False F=1.4096899138612964; hess rejected acc=False F=1.4169391891510201; auglag F=1.409686283650729 inconclusive
- (6, 3, 2000, True, False, 'laplace'): bfgs rejected acc=False F=1.4154940705238945; hess rejected acc=False F=1.4244572776725686; auglag F=1.4154507510395666 inconclusive
- (6, 3, 2000, True, True, 'laplace'): bfgs rejected acc=False F=1.4096874725290633; hess rejected acc=False F=1.4171532678442909; auglag F=1.4096774450502483 inconclusive
- (6, 3, 250, False, False, 'laplace'): bfgs rejected acc=False F=1.4023254496172228; hess rejected acc=False F=1.4196299732261726; auglag F=1.3986072244127215 inconclusive
- (6, 3, 250, False, True, 'laplace'): bfgs rejected acc=False F=1.3434008265987787; hess rejected acc=False F=1.3437081537278397; auglag F=1.343972004024594 inconclusive
- (6, 3, 250, True, False, 'laplace'): bfgs rejected acc=False F=1.396099185182445; hess rejected acc=False F=1.416543535976225; auglag F=1.3952238350559565 inconclusive
- (6, 3, 250, True, True, 'laplace'): bfgs rejected acc=False F=1.3369746494240207; hess rejected acc=False F=1.3361057390261244; auglag F=1.3360159983311597 inconclusive
