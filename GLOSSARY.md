# Optimizer audit

Language for assessing fitted solutions and completion of optimizer remediation.

## Language

**Raw solver status**:
The backend's termination verdict and reason, including success, stall or budget
exit. It does not establish convergence of the returned point.
_Avoid_: Verified convergence

**Verified first-order convergence**:
The returned point passes all applicable smooth feasibility, stationarity,
multiplier-sign and complementarity checks, with inconclusive checks excluded.
This is neither full audit acceptance nor a claim of local or global optimality.
_Avoid_: Raw solver success, accepted solution

**Accepted solution**:
A fitted point that passes the applicable independent model, evaluation and
constrained-solution checks. Resource compliance or raw solver success alone
does not establish acceptance.
_Avoid_: Successful fit (when referring only to backend status)

**Resource compliance**:
A fit's measured memory and time satisfy the declared workload budgets.
Resource compliance is one acceptance requirement, not numerical certification
or completion of a remediation package.
_Avoid_: Accepted solution, completed fix

**Inconclusive solution validity**:
The available independent evidence cannot establish whether a fitted point meets
the applicable validity requirements. It establishes neither acceptance nor a
demonstrated mathematical failure.
_Avoid_: Accepted, rejected
