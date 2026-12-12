"""How fitting depends on the global Bernstein caches, and what bounding them costs.

Evidence for wayfinder ticket #289 (map #287). Measurement only: no library
code is changed. The two module caches in ``mltpy.basis`` are swapped for
``OrderedDict`` subclasses driven by one policy controller. Under
``current`` they behave exactly like the library's caches (same keys, values,
entry caps and LRU order); the other policies are harness-local prototypes of
the candidates on the map:

``native``       the library's own ``OrderedDict`` caches (harness-overhead
                 control; no traffic counts).
``current``      library behaviour (entry caps 64 raw / 32 assembled).
``bypass``       every lookup misses, nothing is inserted (worst case of an
                 undersized budget).
``budget:<MiB>`` byte-budgeted LRU over both caches, entry caps lifted.
                 Payload = key bytes + array bytes, arrays counted once by base
                 buffer (the raw ``B`` is the assembled ``B``). One global
                 recency order. An entry larger than the whole budget is not
                 inserted and evicts nothing; otherwise insert, then evict the
                 least recently used entry until the payload fits.
``thresh:<MiB>`` entry caps kept; an entry whose own bytes (key + arrays, not
                 deduplicated) exceed the threshold is not inserted.
``local``        fit-local holding: inside a public call's scope (``fit``,
                 ``confint``) the caches are unbounded and private to it, and
                 are dropped when it returns; outside a scope every lookup
                 misses. Models a fit that owns ``(B, dB)`` per distinct y for
                 its lifetime.

    python harness.py fit      --workload boxcox_exact_1e4 --out results/fit/...json
    python harness.py memory   --workload boxcox_exact_1e4 --out results/mem/...json
    python harness.py evict    --out results/evict.json
    python harness.py list
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import scipy

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))

import mltpy  # noqa: E402
import mltpy.basis as mb  # noqa: E402
from mltpy import (  # noqa: E402
    MLT,
    BernsteinBasis,
    BoxCox,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel,
    Coxph,
    InteractionBasis,
    OptimizerConfig,
    Survreg,
)

SEED = 0
MIB = 2.0**20
LIB_RAW_CAP = mb._BERNSTEIN_CACHE_MAXSIZE
LIB_ASM_CAP = mb._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE
HUGE = 10**12
SLOW_S = 60.0  # seconds for the whole warm-up pass


# ---------------------------------------------------------------------------
# Policy-driven caches
# ---------------------------------------------------------------------------


def _base(a: np.ndarray) -> np.ndarray:
    while a.base is not None and isinstance(a.base, np.ndarray):
        a = a.base
    return a


def _arrays(value: Any) -> tuple[np.ndarray, ...]:
    return tuple(value) if isinstance(value, tuple) else (value,)


def _key_bytes(key: tuple[Any, ...]) -> int:
    return len(key[-1])


class Controller:
    """Shared accounting and policy for both caches."""

    def __init__(self) -> None:
        self.policy = "current"
        self.budget = 0
        self.thresh = 0
        self.in_scope = False
        self.clock = 0
        self.stamp: dict[tuple[str, Any], int] = {}
        self.refs: dict[int, int] = {}
        self.payload = 0
        self.peak = 0
        self.caches: dict[str, PolicyCache] = {}
        self.reset_counts()

    # -- counters -----------------------------------------------------------
    def reset_counts(self) -> None:
        self.c: dict[str, int] = {
            f"{n}_{s}": 0
            for n in ("raw", "asm")
            for s in ("hits", "misses", "inserts", "evictions", "refused")
        }
        self.keys_seen: dict[str, set[int]] = {"raw": set(), "asm": set()}
        self.entry_sizes: dict[str, list[int]] = {"raw": [], "asm": []}
        self.peak = self.payload

    # -- policy -------------------------------------------------------------
    def set_policy(self, spec: str) -> None:
        self.clear()
        self.policy, _, arg = spec.partition(":")
        if self.policy == "native":
            mb._bernstein_cache = OrderedDict()  # type: ignore[assignment]
            mb._bernstein_assembled_cache = OrderedDict()  # type: ignore[assignment]
        else:
            mb._bernstein_cache = self.caches["raw"]  # type: ignore[assignment]
            mb._bernstein_assembled_cache = self.caches["asm"]  # type: ignore[assignment]
        self.budget = int(float(arg) * MIB) if self.policy == "budget" else 0
        self.thresh = int(float(arg) * MIB) if self.policy == "thresh" else 0
        caps = self.policy in ("current", "thresh", "native")
        mb._BERNSTEIN_CACHE_MAXSIZE = LIB_RAW_CAP if caps else HUGE
        mb._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE = LIB_ASM_CAP if caps else HUGE
        self.in_scope = False

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        """A public call's lifetime under ``local``; a no-op otherwise."""
        if self.policy != "local":
            yield
            return
        self.clear(collect=False)
        self.in_scope = True
        try:
            yield
        finally:
            self.in_scope = False
            self.clear(collect=False)

    def serving(self) -> bool:
        if self.policy == "bypass":
            return False
        if self.policy == "local":
            return self.in_scope
        return True

    # -- accounting ---------------------------------------------------------
    def _add(self, name: str, key: Any, value: Any) -> int:
        added = _key_bytes(key)
        for a in _arrays(value):
            b = _base(a)
            r = self.refs.get(id(b), 0)
            if r == 0:
                added += b.nbytes
            self.refs[id(b)] = r + 1
        self.payload += added
        self.peak = max(self.peak, self.payload)
        return added

    def _remove(self, name: str, key: Any, value: Any) -> None:
        self.payload -= _key_bytes(key)
        for a in _arrays(value):
            b = _base(a)
            r = self.refs[id(b)] - 1
            if r == 0:
                del self.refs[id(b)]
                self.payload -= b.nbytes
            else:
                self.refs[id(b)] = r
        self.stamp.pop((name, key), None)

    def touch(self, name: str, key: Any) -> None:
        self.clock += 1
        self.stamp[(name, key)] = self.clock

    def own_bytes(self, key: Any, value: Any) -> int:
        return _key_bytes(key) + sum(_base(a).nbytes for a in _arrays(value))

    def evict_to_budget(self) -> None:
        while self.payload > self.budget:
            oldest: tuple[int, PolicyCache] | None = None
            for cache in self.caches.values():
                if len(cache):
                    k = next(iter(cache))
                    s = self.stamp[(cache.name, k)]
                    if oldest is None or s < oldest[0]:
                        oldest = (s, cache)
            if oldest is None:
                return
            oldest[1].popitem(last=False)

    def clear(self, collect: bool = True) -> None:
        for cache in self.caches.values():
            OrderedDict.clear(cache)
        for cache in (mb._bernstein_cache, mb._bernstein_assembled_cache):
            if not isinstance(cache, PolicyCache):
                cache.clear()
        self.stamp.clear()
        self.refs.clear()
        self.payload = 0
        if collect:
            gc.collect()


CTL = Controller()


class PolicyCache(OrderedDict):  # type: ignore[type-arg]
    """Drop-in for the library's cache dict, routed through ``CTL``."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        CTL.caches[name] = self

    def get(self, key: Any, default: Any = None) -> Any:  # noqa: D102
        CTL.keys_seen[self.name].add(hash(key))
        if not CTL.serving():
            CTL.c[f"{self.name}_misses"] += 1
            return default
        v = super().get(key, default)
        if v is None:
            CTL.c[f"{self.name}_misses"] += 1
        else:
            CTL.c[f"{self.name}_hits"] += 1
            CTL.touch(self.name, key)
        return v

    def __setitem__(self, key: Any, value: Any) -> None:
        if not CTL.serving():
            return
        own = CTL.own_bytes(key, value)
        CTL.entry_sizes[self.name].append(own)
        if CTL.policy == "thresh" and own > CTL.thresh:
            CTL.c[f"{self.name}_refused"] += 1
            return
        if CTL.policy == "budget" and own > CTL.budget:
            CTL.c[f"{self.name}_refused"] += 1
            return
        if key in self:  # replace (never happens in the library; kept exact)
            CTL._remove(self.name, key, super().__getitem__(key))
        super().__setitem__(key, value)
        CTL.c[f"{self.name}_inserts"] += 1
        CTL.touch(self.name, key)
        CTL._add(self.name, key, value)
        if CTL.policy == "budget":
            CTL.evict_to_budget()

    def move_to_end(self, key: Any, last: bool = True) -> None:  # noqa: D102
        super().move_to_end(key, last)

    def popitem(self, last: bool = True) -> Any:  # noqa: D102
        k, v = super().popitem(last=last)
        CTL.c[f"{self.name}_evictions"] += 1
        CTL._remove(self.name, k, v)
        return k, v


RAW = PolicyCache("raw")
ASM = PolicyCache("asm")
mb._bernstein_cache = RAW  # type: ignore[assignment]
mb._bernstein_assembled_cache = ASM  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------


def cfg() -> OptimizerConfig:
    return OptimizerConfig(random_state=SEED)


def _shift_data(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rx = np.random.default_rng(7)
    X = rx.uniform(-1, 1, (n, 3))
    r = np.random.default_rng(11 + n)
    y = np.clip(
        np.exp(0.5 * r.normal(size=n) + 0.7 + X @ [0.3, -0.2, 0.1]), 0.05, 9.95
    )
    cens = r.uniform(size=n) < 0.3
    return y, X, cens


@dataclass
class Workload:
    name: str
    path: str
    n: int
    fit: Callable[[], Any]
    confint: bool = False


def _q(f: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def workloads() -> dict[str, Workload]:
    W: dict[str, Workload] = {}

    def add(w: Workload) -> None:
        W[w.name] = w

    for n in (1_000, 10_000, 100_000):
        tag = f"{n:.0e}".replace("+0", "").replace("+", "")
        y, X, cens = _shift_data(n)
        rc = CensoredData.right_censored(y, cens)

        add(Workload(
            f"boxcox_exact_{tag}", "exact shift, BoxCox x3, order 6", n,
            lambda y=y, X=X: BoxCox(support=(0.0, 10.0), order=6,
                                    optimizer_config=cfg()).fit(y, X=X)))
        add(Workload(
            f"coxph_right_{tag}", "right-censored 30%, Coxph x3, order 6", n,
            lambda rc=rc, X=X: Coxph(support=(0.0, 10.0), order=6,
                                     optimizer_config=cfg()).fit(rc, X=X)))
        add(Workload(
            f"survreg_right_{tag}", "right-censored Survreg weibull (log y)", n,
            lambda rc=rc, X=X: Survreg(support=(0.04, 10.5), distribution="weibull",
                                       order=6, optimizer_config=cfg()).fit(rc, X=X)))
        add(Workload(
            f"mlt_exact_o20_{tag}", "exact, MLT order 20, no X", n,
            lambda y=y: MLT(order=20, support=(0.0, 10.0),
                            optimizer_config=cfg()).fit(y)))

        # interval-censored: 70% exact, 30% in [0.8 y, 1.25 y]
        lo = np.where(cens, 0.8 * y, y)
        hi = np.where(cens, np.minimum(1.25 * y, 9.99), y)
        ex = np.where(cens, np.nan, y)
        ic = CensoredData(exact=ex, lower=lo, upper=hi)
        add(Workload(
            f"mlt_interval_{tag}", "70% exact + 30% interval, BoxCox x3", n,
            lambda ic=ic, X=X: BoxCox(support=(0.0, 10.0), order=6,
                                      censoring=CensoringType.INTERVAL,
                                      optimizer_config=cfg()).fit(ic, X=X)))

        lc = CensoredData.left_censored(y, cens)
        add(Workload(
            f"mlt_left_{tag}", "left-censored 30%, MLT, order 6", n,
            lambda lc=lc: MLT(order=6, support=(0.0, 10.0),
                              censoring=CensoringType.LEFT,
                              optimizer_config=cfg()).fit(lc)))

        tl = y * np.random.default_rng(5).uniform(0.0, 0.5, n)
        tr = CensoredData.left_truncated(y, tl, censored=cens)
        add(Workload(
            f"coxph_trunc_{tag}", "left-truncated + right-censored, Coxph x3 (K=5)",
            n,
            lambda tr=tr, X=X: Coxph(support=(0.0, 10.0), order=6,
                                     optimizer_config=cfg()).fit(tr, X=X)))

        w = np.random.default_rng(9).uniform(0.5, 2.0, n)
        off = np.random.default_rng(10).normal(0.0, 0.2, n)
        add(Workload(
            f"boxcox_wo_{tag}", "exact, BoxCox x3, weights + offset", n,
            lambda y=y, X=X, w=w, off=off: BoxCox(
                support=(0.0, 10.0), order=6, optimizer_config=cfg()
            ).fit(y, X=X, weights=w, offset=off)))

        Xs = np.random.default_rng(22).uniform(-1, 1, (n, 1))
        add(Workload(
            f"boxcox_scaled_{tag}", "exact, BoxCox x1 + scaling x1", n,
            lambda y=y, X=X, Xs=Xs: BoxCox(
                support=(0.0, 10.0), order=6, optimizer_config=cfg(), scaling=Xs
            ).fit(y, X=X[:, :1])))

        r = np.random.default_rng(20261031)
        Xi = r.uniform(-1, 1, (n, 1))
        yi = np.clip(r.normal(0.4 * Xi[:, 0], 1), -3.9, 3.9)

        def ia(yi: np.ndarray = yi, Xi: np.ndarray = Xi) -> Any:
            ib = InteractionBasis(
                y_basis=BernsteinBasis(order=4, support=(-4.0, 4.0)),
                x_basis=BernsteinBasis(order=2, support=(-1.0, 1.0)))
            return ConditionalTransformationModel(
                basis=ib, base_distribution="normal",
                optimizer_config=cfg()).fit(yi, Xi)

        add(Workload(f"ia_bs4x2_{tag}", "interaction Bs4 x Bs2, exact", n, ia))

    # profile confint (fit + confint(type="profile")) at n = 1000
    for base in ("boxcox_exact_1e3", "coxph_right_1e3"):
        b = W[base]
        add(Workload(f"profile_{base}", f"profile confint on {base}", b.n, b.fit,
                     confint=True))
    return W


# Which (workload) cells run. Large-n cells only where the fit is affordable.
DEFAULT_SET = [
    "boxcox_exact_1e3", "boxcox_exact_1e4", "boxcox_exact_1e5",
    "mlt_exact_o20_1e4", "mlt_exact_o20_1e5",
    "coxph_right_1e3", "coxph_right_1e4", "coxph_right_1e5",
    "survreg_right_1e3", "survreg_right_1e4", "survreg_right_1e5",
    "mlt_interval_1e3", "mlt_interval_1e4", "mlt_interval_1e5",
    "mlt_left_1e3", "mlt_left_1e4",
    "coxph_trunc_1e3",
    "boxcox_wo_1e4", "boxcox_scaled_1e4",
    "ia_bs4x2_1e3", "ia_bs4x2_1e4",
    "profile_boxcox_exact_1e3", "profile_coxph_right_1e3",
]

POLICIES = [
    "native", "current", "bypass", "budget:4", "budget:16", "budget:64", "budget:256",
    "thresh:4", "thresh:16", "local",
]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def env() -> dict[str, Any]:
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "src"],
                           capture_output=True, text=True, check=False).stdout.strip()
    return {
        "git_rev": rev, "src_dirty": bool(dirty), "python": sys.version.split()[0],
        "numpy": np.__version__, "scipy": scipy.__version__,
        "mltpy_file": mltpy.__file__, "machine": platform.machine(),
        "platform": platform.platform(), "cpu_count": psutil.cpu_count(),
        "mem_total_gib": psutil.virtual_memory().total / 2**30,
        "load_avg": list(psutil.getloadavg()),
        "lib_raw_cap": LIB_RAW_CAP, "lib_asm_cap": LIB_ASM_CAP,
    }


def _fingerprint(model: Any) -> dict[str, Any]:
    res = model.result_
    return {
        "theta_hex": np.asarray(model.theta_, dtype=float).tobytes().hex(),
        "loglik_hex": float(res.log_likelihood).hex(),
        "loglik": float(res.log_likelihood),
        "converged": bool(res.converged),
    }


def one_run(w: Workload) -> dict[str, Any]:
    """Fit (and confint) once under the active policy, cold caches."""
    CTL.clear()
    CTL.reset_counts()
    gc.collect()
    t0 = time.perf_counter()
    with CTL.scope():
        model = _q(w.fit)
    t_fit = time.perf_counter() - t0
    out: dict[str, Any] = {"t_fit": t_fit, "fit_counts": dict(CTL.c),
                           "fit_peak_payload": CTL.peak,
                           "fit_distinct_keys": {k: len(v) for k, v in
                                                 CTL.keys_seen.items()},
                           "fit_entry_sizes": {k: sorted(set(v)) for k, v in
                                               CTL.entry_sizes.items()},
                           "payload_after_fit": CTL.payload,
                           **_fingerprint(model)}
    if w.confint:
        CTL.reset_counts()
        t0 = time.perf_counter()
        with CTL.scope():
            ci = _q(lambda: model.confint(type="profile"))
        out["t_confint"] = time.perf_counter() - t0
        out["ci_hex"] = np.asarray(ci, dtype=float).tobytes().hex()
        out["ci_counts"] = dict(CTL.c)
        out["ci_peak_payload"] = CTL.peak
        out["ci_distinct_keys"] = {k: len(v) for k, v in CTL.keys_seen.items()}
    return out


def run_fit(name: str, reps: int, policies: list[str]) -> dict[str, Any]:
    w = workloads()[name]
    runs: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    warm: dict[str, dict[str, Any]] = {}
    for p in policies:  # warm-up: traffic, fingerprints; timing discarded
        CTL.set_policy(p)
        warm[p] = one_run(w)

    def work(r: dict[str, Any]) -> Any:
        """Basis builds and lookups: hits and misses per cache, fit (+ confint)."""
        t = [{k: v for k, v in r["fit_counts"].items()
              if k.endswith(("hits", "misses"))}]
        if "ci_counts" in r:
            t.append({k: v for k, v in r["ci_counts"].items()
                      if k.endswith(("hits", "misses"))})
        return json.dumps(t, sort_keys=True)

    # A policy whose hits and misses equal ``current``'s (or ``bypass``'s)
    # builds the same bases and returns bit-identical θ, so it does the same
    # work up to cache bookkeeping. On slow cells (warm-up pass > SLOW_S) it
    # is not re-timed: its warm-up run stands as its single bit-checked
    # record, and the tables report the reference's median for it.
    same: dict[str, str] = {}
    for p in policies:
        if p in ("native", "current", "bypass"):
            continue
        for ref_p in ("current", "bypass"):
            if ref_p in warm and work(warm[p]) == work(warm[ref_p]):
                same[p] = ref_p
                break
    warm_total = sum(r["t_fit"] + r.get("t_confint", 0.0) for r in warm.values())
    slow = warm_total > SLOW_S
    timed_pols = [p for p in policies if not (slow and p in same)]
    for p in policies:
        if p not in timed_pols:
            warm[p]["rep"] = -1
            runs[p].append(warm[p])
    for rep in range(reps):
        k = rep % len(timed_pols)
        order = timed_pols[k:] + timed_pols[:k]
        for p in order:
            CTL.set_policy(p)
            r = one_run(w)
            r["rep"] = rep
            r["load_avg"] = list(psutil.getloadavg())
            runs[p].append(r)
    CTL.set_policy("current")
    summary: dict[str, Any] = {}
    ref = runs["current"][0]
    for p, rs in runs.items():
        tf = [r["t_fit"] for r in rs]
        s: dict[str, Any] = {
            "same_work_as": same.get(p),
            "timed_reps": 0 if p not in timed_pols else reps,
            "median_fit_s": statistics.median(tf), "min_fit_s": min(tf),
            "max_fit_s": max(tf),
            "theta_bit_identical": all(r["theta_hex"] == ref["theta_hex"] for r in rs),
            "loglik_bit_identical": all(r["loglik_hex"] == ref["loglik_hex"]
                                        for r in rs),
        }
        if w.confint:
            tc = [r["t_confint"] for r in rs]
            s["median_confint_s"] = statistics.median(tc)
            s["ci_bit_identical"] = all(r["ci_hex"] == ref["ci_hex"] for r in rs)
        summary[p] = s
    return {"workload": name, "path": w.path, "n": w.n, "reps": reps,
            "policies": policies, "slow_s": SLOW_S, "slow": slow,
            "warm_total_s": warm_total, "env": env(),
            "summary": summary, "runs": runs,
            "warmup": {p: {k: v for k, v in r.items() if k != "rep"}
                       for p, r in warm.items()}}


def run_memory(name: str, policies: list[str]) -> dict[str, Any]:
    """Peak traced memory (tracemalloc) of one fit per policy, cold caches."""
    w = workloads()[name]
    out: dict[str, Any] = {}
    for p in policies:
        CTL.set_policy(p)
        CTL.reset_counts()
        gc.collect()
        tracemalloc.start()
        base, _ = tracemalloc.get_traced_memory()
        with CTL.scope():
            model = _q(w.fit)
            cur_in, peak_in = tracemalloc.get_traced_memory()
            payload_in = CTL.payload
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[p] = {"traced_peak_mib": (peak - base) / MIB,
                  "traced_retained_after_mib": (cur - base) / MIB,
                  "cache_peak_payload_mib": CTL.peak / MIB,
                  "cache_payload_end_of_scope_mib": payload_in / MIB,
                  "cache_payload_after_mib": CTL.payload / MIB,
                  **_fingerprint(model)}
        del model
    CTL.set_policy("current")
    return {"workload": name, "path": w.path, "n": w.n, "env": env(), "memory": out}


EVICT_CELLS = ["boxcox_exact_1e4", "boxcox_exact_1e5", "coxph_right_1e4",
               "coxph_right_1e5", "ia_bs4x2_1e4"]


def run_evict(reps: int, cells: list[str]) -> dict[str, Any]:
    """Cost of losing the fit's entries: score(train) and refit, warm vs evicted.

    Under ``current``: fit; time score(train) and a refit with the fit's
    entries resident; then a burst of 32 changing-batch ``predict(density)``
    calls (m = n), check the fit's keys are gone, and time the same calls
    again (first call after the burst, then cleared-cache medians).
    """
    W = workloads()
    out: dict[str, Any] = {"env": env(), "cells": {}}
    for name in cells:
        w = W[name]
        CTL.set_policy("current")
        CTL.clear()
        model = _q(w.fit)
        fit_keys = {("raw", k) for k in RAW} | {("asm", k) for k in ASM}
        y_tr = model._y_train_
        X_tr = getattr(model, "_X_train_", None)
        ia = name.startswith("ia_")

        def score() -> Any:
            if ia:
                return model.score(y_tr.exact if hasattr(y_tr, "exact") else y_tr,
                                   X_tr)
            return model.score(y_tr, X=X_tr) if X_tr is not None and X_tr.size \
                else model.score(y_tr)

        def refit() -> Any:
            return _q(w.fit)

        def timed(f: Callable[[], Any]) -> float:
            t0 = time.perf_counter()
            _q(f)
            return time.perf_counter() - t0

        cell: dict[str, Any] = {}
        # resident: fit's entries in cache
        CTL.clear()
        _q(w.fit)
        cell["score_resident_s"] = statistics.median(timed(score) for _ in range(reps))
        cell["refit_resident_s"] = statistics.median(timed(refit) for _ in range(reps))
        # burst
        CTL.clear()
        _q(w.fit)
        r = np.random.default_rng(123)
        for _ in range(32):
            if ia:
                yn = r.uniform(-3.9, 3.9, w.n)
                model.predict(yn, X_new=r.uniform(-1, 1, (w.n, 1)), what="density")
            else:
                yn = r.uniform(0.05, 9.95, w.n)
                kw = {"X_new": r.uniform(-1, 1, (w.n, 3))}
                model.predict(yn, what="density", **kw)
        live = {("raw", k) for k in RAW} | {("asm", k) for k in ASM}
        cell["fit_keys"] = len(fit_keys)
        cell["fit_keys_surviving_burst"] = len(fit_keys & live)
        cell["payload_after_burst_mib"] = CTL.payload / MIB
        cell["score_after_burst_first_s"] = timed(score)
        # evicted: cleared cache before each timed call
        ts, tr = [], []
        for _ in range(reps):
            CTL.clear()
            ts.append(timed(score))
            CTL.clear()
            tr.append(timed(refit))
        cell["score_evicted_s"] = statistics.median(ts)
        cell["refit_evicted_s"] = statistics.median(tr)
        out["cells"][name] = cell
    return out


def _hits_misses(w: Workload, policy: str) -> tuple[str, float]:
    CTL.set_policy(policy)
    r = one_run(w)
    c = {k: v for k, v in r["fit_counts"].items() if k.endswith(("hits", "misses"))}
    return json.dumps(c, sort_keys=True), r["t_fit"]


def run_minsize(name: str, step_mib: float = 0.25) -> dict[str, Any]:
    """Smallest budget / threshold (MiB, to ``step_mib``) giving current's work.

    Bisects on the fit's hits and misses: a policy whose counts equal
    ``current``'s builds the same bases. The answer and one step below it are
    then checked explicitly.
    """
    w = workloads()[name]
    ref, t_ref = _hits_misses(w, "current")
    out: dict[str, Any] = {"workload": name, "n": w.n, "path": w.path,
                           "t_current_s": t_ref, "env": env()}
    for kind in ("budget", "thresh"):
        lo, hi = 0, int(256 / step_mib)  # in steps; hi passes (checked)
        if _hits_misses(w, f"{kind}:{hi * step_mib}")[0] != ref:
            out[kind] = {"min_mib": None, "note": "256 MiB does not suffice"}
            continue
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _hits_misses(w, f"{kind}:{mid * step_mib}")[0] == ref:
                hi = mid
            else:
                lo = mid
        below = _hits_misses(w, f"{kind}:{(hi - 1) * step_mib}")[0] == ref
        out[kind] = {"min_mib": hi * step_mib, "one_step_below_passes": below}
    CTL.set_policy("current")
    return out


def run_asmset() -> dict[str, Any]:
    """Assembled entries each fit leaves under ``current``: count and bytes."""
    out: dict[str, Any] = {"env": env(), "cells": {}}
    W = workloads()
    for name in DEFAULT_SET:
        if name.startswith("profile_"):
            continue
        CTL.set_policy("current")
        one_run(W[name])
        sizes = [CTL.own_bytes(k, v) for k, v in ASM.items()]
        rows = [int(v[0].shape[0]) for v in ASM.values()]
        out["cells"][name] = {"asm_entries": len(sizes), "asm_bytes": sizes,
                              "asm_rows": rows, "asm_set_bytes": sum(sizes)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "mode", choices=["fit", "memory", "evict", "minsize", "asmset", "list"])
    ap.add_argument("--workload")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--out")
    ap.add_argument("--cells", default=",".join(EVICT_CELLS))
    a = ap.parse_args()
    if a.mode == "list":
        sys.stdout.write("\n".join(DEFAULT_SET) + "\n")
        return
    pol = a.policies.split(",")
    if a.mode == "fit":
        res = run_fit(a.workload, a.reps, pol)
    elif a.mode == "asmset":
        res = run_asmset()
    elif a.mode == "minsize":
        res = run_minsize(a.workload)
    elif a.mode == "memory":
        res = run_memory(a.workload, pol)
    else:
        res = run_evict(a.reps, a.cells.split(","))
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
