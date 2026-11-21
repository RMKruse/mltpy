"""Shared machinery for the #225 structure facts (no production code changed).

Designs, package start, checker problem and feasible-side oracle come from
``research/exp-offset-remeasure`` (run.py / diagnose.py), so the data and the
normalisation are the ones #212 measured.  This module adds an analytic
feasible-side objective with gradient and Hessian, the support-row Hessians,
and small LP helpers.

Model (ADR 0005): h(y|x) = h0(y) * exp(0.5 x_s gamma) + x_d beta + c.
On the feasible set every lower transformation H_lo = h(lo|x) is >= 0
(support row plus monotonicity), so the interval term equals

    -log(F(H_hi) - F(H_lo)) = H_lo + phi(H_hi - H_lo),  phi(u) = -log(1 - e^-u)

and the open top bin contributes -log S(H_lo) = H_lo.  That smooth formula is
``diagnose.feasible_side_problem`` (and the library's feasible side).
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMEASURE = ROOT / "research/exp-offset-remeasure"
sys.path.insert(0, str(REMEASURE))

import diagnose as DG  # noqa: E402
import run as RM  # noqa: E402  (exp-offset-remeasure/run.py)

O = RM.O  # tests/_likelihood_oracle.py
S = RM.S  # tests/_solver_checker.py

type Record = dict[str, Any]


@dataclass
class Smooth:
    """Analytic feasible-side objective F_s (mean NLL) for one design."""

    case: Record

    def __post_init__(self) -> None:
        c = self.case
        basis, y = c["basis"], c["y"]
        self.p = basis.order + 1
        self.X = c["X"]
        self.qd = 0 if self.X is None else self.X.shape[1]
        self.xs = c["scaling"]
        self.qs = self.xs.shape[1]
        self.off = c["offset"]
        self.n = int(y.n)
        self.n_theta = self.p + self.qd + self.qs
        sup = tuple(basis.support)
        lo = np.asarray(y.lower, dtype=float)
        hi = np.asarray(y.upper, dtype=float)
        if not np.all(np.isfinite(lo)):
            raise ValueError("expected finite lower bounds on every row")
        self.right = ~np.isfinite(hi)
        self.both = ~self.right
        self.first = (lo == sup[0]) & self.both
        self.Blo, _ = O.bernstein(np.clip(lo, *sup), basis.order, sup)
        hh = np.where(np.isfinite(hi), hi, sup[0])
        self.Bhi, _ = O.bernstein(np.clip(hh, *sup), basis.order, sup)
        self.Xd = np.zeros((self.n, 0)) if self.X is None else self.X

    # -- parameter blocks -------------------------------------------------
    def split(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, qd = self.p, self.qd
        return t[:p], t[p : p + qd], t[p + qd :]

    def H(self, t: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tb, beta, gam = self.split(t)
        e = np.exp(0.5 * (self.xs @ gam))
        h0 = B @ tb
        return h0 * e + self.Xd @ beta + self.off, h0

    def dH(self, t: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """H, and its n x n_theta Jacobian."""
        tb, beta, gam = self.split(t)
        e = np.exp(0.5 * (self.xs @ gam))
        h0 = B @ tb
        J = np.hstack([B * e[:, None], self.Xd, 0.5 * (h0 * e)[:, None] * self.xs])
        return h0 * e + self.Xd @ beta + self.off, J

    def d2H(self, t: np.ndarray, B: np.ndarray, w: np.ndarray) -> np.ndarray:
        """sum_i w_i * Hessian of H_i (theta_b-gamma and gamma-gamma blocks)."""
        tb, _, gam = self.split(t)
        e = np.exp(0.5 * (self.xs @ gam))
        h0 = B @ tb
        out = np.zeros((self.n_theta, self.n_theta))
        g0 = self.p + self.qd
        cross = 0.5 * (B * (w * e)[:, None]).T @ self.xs  # p x qs
        out[: self.p, g0:] = cross
        out[g0:, : self.p] = cross.T
        out[g0:, g0:] = 0.25 * (self.xs * (w * h0 * e)[:, None]).T @ self.xs
        return out

    # -- objective --------------------------------------------------------
    def rows(self, t: np.ndarray) -> np.ndarray:
        Hlo, _ = self.H(t, self.Blo)
        Hhi, _ = self.H(t, self.Bhi)
        out = Hlo.copy()
        d = (Hhi - Hlo)[self.both]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[self.both] += -np.log(-np.expm1(-d))
        return out

    def F(self, t: np.ndarray) -> float:
        return float(np.sum(self.rows(t)) / self.n)

    def grad(self, t: np.ndarray) -> np.ndarray:
        Hlo, Jlo = self.dH(t, self.Blo)
        Hhi, Jhi = self.dH(t, self.Bhi)
        g = Jlo.sum(axis=0)
        b = self.both
        d = Hhi[b] - Hlo[b]
        dphi = -1.0 / np.expm1(d)
        g += dphi @ (Jhi[b] - Jlo[b])
        return g / self.n

    def hess(self, t: np.ndarray) -> np.ndarray:
        Hlo, Jlo = self.dH(t, self.Blo)
        Hhi, Jhi = self.dH(t, self.Bhi)
        b = self.both
        d = Hhi[b] - Hlo[b]
        dphi = -1.0 / np.expm1(d)
        d2phi = np.exp(d) / np.expm1(d) ** 2
        Jd = Jhi[b] - Jlo[b]
        Hm = (Jd * d2phi[:, None]).T @ Jd
        w_lo = np.ones(self.n)
        w_lo[b] -= dphi
        w_hi = np.zeros(self.n)
        w_hi[b] = dphi
        Hm += self.d2H(t, self.Blo, w_lo) + self.d2H(t, self.Bhi, w_hi)
        return Hm / self.n

    # -- support rows g_i = theta_0 e_i + x_d beta + c_i -------------------
    def support(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tb, beta, gam = self.split(t)
        e = np.exp(0.5 * (self.xs @ gam))
        J = np.zeros((self.n, self.n_theta))
        J[:, 0] = e
        J[:, self.p : self.p + self.qd] = self.Xd
        J[:, self.p + self.qd :] = 0.5 * (tb[0] * e)[:, None] * self.xs
        return tb[0] * e + self.Xd @ beta + self.off, J

    def support_hess(self, t: np.ndarray, w: np.ndarray) -> np.ndarray:
        """sum_i w_i * Hessian of support row i."""
        tb, _, gam = self.split(t)
        e = np.exp(0.5 * (self.xs @ gam))
        out = np.zeros((self.n_theta, self.n_theta))
        g0 = self.p + self.qd
        cross = 0.5 * (w * e) @ self.xs  # qs
        out[0, g0:] = cross
        out[g0:, 0] = cross
        out[g0:, g0:] = 0.25 * (self.xs * (w * tb[0] * e)[:, None]).T @ self.xs
        return out


def mono_matrix(p: int, n_theta: int) -> np.ndarray:
    A = np.zeros((p - 1, n_theta))
    A[:, :p] = np.diff(np.eye(p), axis=0)
    return A


def rank_svd(M: np.ndarray) -> tuple[int, list[int], np.ndarray]:
    """The checker's rank rule on M (columns = active rows): ranks at 1, 10, 0.1."""
    sv = np.linalg.svd(M, compute_uv=False)
    tol = 100 * np.finfo(float).eps * max(M.shape) * (sv[0] if sv.size else 0)
    ranks = [int(np.sum(sv > tol * f)) for f in (1, 10, 0.1)]
    return ranks[0], ranks, sv


LP_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def lp(c: np.ndarray, **kw: Any) -> Any:
    """HiGHS with feasibility tolerances 1e-10 (default 1e-7 is too loose here)."""
    return linprog(c, method="highs", options=LP_OPTIONS, **kw)


def null_space(M: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of {d : M d = 0} (rows of M are constraints)."""
    if M.shape[0] == 0:
        return np.eye(M.shape[1])
    _, s, Vt = np.linalg.svd(M)
    r = int(np.sum(s > rtol * (s[0] if s.size else 0)))
    return Vt[r:].T


def clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else str(f)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def provenance(extra: Record | None = None) -> Record:
    import mltpy

    src = Path(mltpy.__file__).parent
    h = hashlib.sha256()
    for f in sorted(src.glob("*.py")):
        h.update(f.read_bytes())

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()

    out: Record = {
        "evidence_checkout": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "src_dirty": git("status", "--porcelain", "--", "src", "tests"),
        "library_source_sha256": h.hexdigest(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "threads": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
    if extra:
        out.update(extra)
    return out
