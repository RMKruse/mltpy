"""What the global Bernstein caches retain and serve on prediction paths.

Evidence for wayfinder ticket #288 (map #287). Measurement only: no library
code is changed. The two module caches in ``mltpy.basis`` are swapped for
``OrderedDict`` subclasses that count hits, misses, inserts and evictions;
lookup, insertion and eviction behaviour is unchanged (same keys, same
values, same LRU order).

    python harness.py inserts   --out results/inserts.json
    python harness.py retention --out results/retention.json
    python harness.py hits      --out results/hits.json

``inserts``   which public call inserts what, per cache, at m = 1000.
``retention`` retained payload after k = 1..64 changing-batch calls.
``hits``      repeated-grid prediction: cache hit vs forced miss.

Payload = content-key bytes + array bytes, arrays deduplicated by their base
buffer across both caches (the raw cache's ``B`` is the same object as the
assembled cache's ``B``). Process RSS is reported separately and is not the
payload.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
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
    BernsteinBasis,
    BoxCox,
    CensoredData,
    CensoringType,
    Colr,
    ConditionalTransformationModel,
    Coxph,
    InteractionBasis,
    Lehmann,
    Lm,
    OptimizerConfig,
    Polr,
    Survreg,
)

SEED = 0
MIB = 2.0**20
PROC = psutil.Process()


# ---------------------------------------------------------------------------
# Instrumented caches
# ---------------------------------------------------------------------------


class CountingCache(OrderedDict):  # type: ignore[type-arg]
    """OrderedDict that counts traffic; behaviour identical to the original."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.reset_counts()

    def reset_counts(self) -> None:
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.evictions = 0

    def get(self, key: Any, default: Any = None) -> Any:  # noqa: D102
        v = super().get(key, default)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def __setitem__(self, key: Any, value: Any) -> None:
        if key not in self:
            self.inserts += 1
        super().__setitem__(key, value)

    def popitem(self, last: bool = True) -> Any:  # noqa: D102
        self.evictions += 1
        return super().popitem(last=last)


RAW = CountingCache("raw")
ASM = CountingCache("assembled")
mb._bernstein_cache = RAW  # type: ignore[assignment]
mb._bernstein_assembled_cache = ASM  # type: ignore[assignment]


def clear_caches() -> None:
    RAW.clear()
    ASM.clear()
    RAW.reset_counts()
    ASM.reset_counts()
    gc.collect()


def reset_counts() -> None:
    RAW.reset_counts()
    ASM.reset_counts()


def counts() -> dict[str, int]:
    return {
        "raw_hits": RAW.hits,
        "raw_misses": RAW.misses,
        "raw_inserts": RAW.inserts,
        "raw_evictions": RAW.evictions,
        "asm_hits": ASM.hits,
        "asm_misses": ASM.misses,
        "asm_inserts": ASM.inserts,
        "asm_evictions": ASM.evictions,
    }


def _base(a: np.ndarray) -> np.ndarray:
    while a.base is not None and isinstance(a.base, np.ndarray):
        a = a.base
    return a


def payload(keys_subset: set[Any] | None = None) -> dict[str, Any]:
    """Retained payload of both caches, arrays deduplicated by base buffer.

    ``keys_subset`` restricts the count to entries whose key is in the set
    (used to track the fit's own entries).
    """
    seen: set[int] = set()
    raw_arr = asm_arr = shared = raw_key = asm_key = 0
    raw_ids: set[int] = set()
    for k, v in RAW.items():
        if keys_subset is not None and ("raw", k) not in keys_subset:
            continue
        raw_key += len(k[1])
        b = _base(v)
        raw_ids.add(id(b))
        if id(b) not in seen:
            seen.add(id(b))
            raw_arr += b.nbytes
    for k, (B, dB) in ASM.items():
        if keys_subset is not None and ("asm", k) not in keys_subset:
            continue
        asm_key += len(k[2])
        for a in (B, dB):
            b = _base(a)
            if id(b) in raw_ids:
                shared += b.nbytes
            if id(b) not in seen:
                seen.add(id(b))
                asm_arr += b.nbytes
    total = raw_arr + asm_arr + raw_key + asm_key
    return {
        "raw_entries": len(RAW) if keys_subset is None else None,
        "asm_entries": len(ASM) if keys_subset is None else None,
        "raw_key_bytes": raw_key,
        "asm_key_bytes": asm_key,
        "raw_array_bytes": raw_arr,
        "asm_array_bytes_unshared": asm_arr,
        "shared_bytes": shared,
        "total_bytes": total,
        "total_mib": total / MIB,
    }


def entry_table() -> list[dict[str, Any]]:
    """One row per cache entry: key bytes, array bytes, shape, sharing."""
    rows: list[dict[str, Any]] = []
    asm_B = {id(_base(B)) for (B, _dB) in ASM.values()}
    for k, v in RAW.items():
        rows.append({
            "cache": "raw", "degree": k[0], "key_bytes": len(k[1]),
            "shape": list(v.shape), "array_bytes": _base(v).nbytes,
            "shared_with_asm": id(_base(v)) in asm_B,
        })
    for k, (B, dB) in ASM.items():
        rows.append({
            "cache": "asm", "degree": k[0], "support": list(k[1]),
            "key_bytes": len(k[2]), "shape": list(B.shape),
            "array_bytes": _base(B).nbytes + _base(dB).nbytes,
            "B_bytes": _base(B).nbytes, "dB_bytes": _base(dB).nbytes,
        })
    return rows


def env() -> dict[str, Any]:
    import subprocess

    rev = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "src"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return {
        "git_rev": rev,
        "src_dirty": bool(dirty),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mltpy_file": mltpy.__file__,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": psutil.cpu_count(),
        "mem_total_gib": psutil.virtual_memory().total / 2**30,
        "load_avg": list(psutil.getloadavg()),
        "raw_maxsize": mb._BERNSTEIN_CACHE_MAXSIZE,
        "asm_maxsize": mb._BERNSTEIN_ASSEMBLED_CACHE_MAXSIZE,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def cfg() -> OptimizerConfig:
    return OptimizerConfig(random_state=SEED)


N_FIT = 1000


def _shift_data(n: int = N_FIT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rx = np.random.default_rng(7)
    X = rx.uniform(-1, 1, (n, 3))
    r = np.random.default_rng(11 + n)
    y = np.clip(np.exp(0.5 * r.normal(size=n) + 0.7 + X @ [0.3, -0.2, 0.1]),
                0.05, 9.95)
    cens = r.uniform(size=n) < 0.3
    return y, X, cens


def _ia_data(n: int = N_FIT) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(20261031)
    Xi = r.uniform(-1, 1, (n, 1))
    yi = np.clip(r.normal(0.4 * Xi[:, 0], 1), -3.9, 3.9)
    return yi, Xi


class Spec:
    """A fitted model plus generators for its prediction inputs."""

    def __init__(
        self,
        name: str,
        path: str,
        fit: Callable[[], Any],
        y_new: Callable[[np.random.Generator, int], np.ndarray],
        X_new: Callable[[np.random.Generator, int], np.ndarray | None],
        Xs_new: Callable[[np.random.Generator, int], np.ndarray | None] | None = None,
        score_args: Callable[[], tuple[tuple[Any, ...], dict[str, Any]]] | None = None,
        whats: tuple[str, ...] = (
            "trafo", "distribution", "survivor", "density", "hazard", "quantile"),
        confband: bool = True,
        residuals: tuple[str, ...] = ("score",),
        polr: bool = False,
    ) -> None:
        self.name = name
        self.path = path
        self.fit = fit
        self.y_new = y_new
        self.X_new = X_new
        self.Xs_new = Xs_new or (lambda r, m: None)
        self.score_args = score_args
        self.whats = whats
        self.confband = confband
        self.residuals = residuals
        self.polr = polr


def _x3(r: np.random.Generator, m: int) -> np.ndarray:
    return r.uniform(-1, 1, (m, 3))


def _x1(r: np.random.Generator, m: int) -> np.ndarray:
    return r.uniform(-1, 1, (m, 1))


def _ypos(r: np.random.Generator, m: int) -> np.ndarray:
    return r.uniform(0.05, 9.95, m)


def _yia(r: np.random.Generator, m: int) -> np.ndarray:
    return r.uniform(-3.9, 3.9, m)


def specs(order: int = 6) -> dict[str, Spec]:
    y, X, cens = _shift_data()
    rc = CensoredData.right_censored(y, cens)
    yi, Xi = _ia_data()
    Xs = np.random.default_rng(22).uniform(-1, 1, (N_FIT, 1))
    S: dict[str, Spec] = {}

    def q(m: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return m

    S["boxcox_x3"] = Spec(
        "boxcox_x3", "shift exact (BoxCox)",
        lambda: BoxCox(support=(0.0, 10.0), order=order,
                       optimizer_config=cfg()).fit(y, X=X),
        _ypos, _x3, score_args=lambda: ((y,), {"X": X}))
    S["boxcox_scaled"] = Spec(
        "boxcox_scaled", "shift + scaling (BoxCox scaling=)",
        lambda: BoxCox(support=(0.0, 10.0), order=order, optimizer_config=cfg(),
                       scaling=Xs).fit(y, X=X[:, :1]),
        _ypos, _x1, _x1, score_args=None, confband=True)
    S["colr_x3"] = Spec(
        "colr_x3", "shift exact (Colr)",
        lambda: Colr(support=(0.0, 10.0), order=order,
                     optimizer_config=cfg()).fit(y, X=X),
        _ypos, _x3, score_args=lambda: ((y,), {"X": X}))
    S["lm_x3"] = Spec(
        "lm_x3", "shift exact (Lm, order 1)",
        lambda: Lm(support=(0.0, 10.0), optimizer_config=cfg()).fit(y, X=X),
        _ypos, _x3, score_args=lambda: ((y,), {"X": X}))
    S["mlt_right"] = Spec(
        "mlt_right", "right-censored baseline (MLT)",
        lambda: mltpy.MLT(order=order, support=(0.0, 10.0),
                          censoring=CensoringType.RIGHT,
                          optimizer_config=cfg()).fit(rc),
        _ypos, lambda r, m: None, score_args=lambda: ((rc,), {}),
        residuals=("score", "cox-snell", "deviance"))
    S["coxph_x3"] = Spec(
        "coxph_x3", "right-censored shift (Coxph)",
        lambda: Coxph(support=(0.0, 10.0), order=order,
                      optimizer_config=cfg()).fit(rc, X=X),
        _ypos, _x3, score_args=lambda: ((rc,), {"X": X}),
        residuals=("score", "cox-snell", "deviance"))
    S["lehmann_x3"] = Spec(
        "lehmann_x3", "right-censored shift (Lehmann)",
        lambda: Lehmann(support=(0.0, 10.0), order=order,
                        optimizer_config=cfg()).fit(rc, X=X),
        _ypos, _x3, score_args=lambda: ((rc,), {"X": X}))
    S["survreg_x3"] = Spec(
        "survreg_x3", "right-censored Survreg (LogBernsteinBasis)",
        lambda: Survreg(support=(0.04, 10.5), distribution="weibull", order=order,
                        optimizer_config=cfg()).fit(rc, X=X),
        _ypos, _x3, score_args=lambda: ((rc,), {"X": X}))

    def ia(oy: int, ox: int, scaling: np.ndarray | None) -> Callable[[], Any]:
        def make() -> Any:
            ib = InteractionBasis(
                y_basis=BernsteinBasis(order=oy, support=(-4.0, 4.0)),
                x_basis=BernsteinBasis(order=ox, support=(-1.0, 1.0)))
            return ConditionalTransformationModel(
                basis=ib, base_distribution="normal", scaling=scaling,
                optimizer_config=cfg()).fit(yi, Xi)
        return make

    S["ia_bs4x2"] = Spec(
        "ia_bs4x2", "interaction Bs4 x Bs2",
        ia(4, 2, None), _yia, _x1, score_args=lambda: ((yi, Xi), {}),
        confband=True)
    Xsi = np.random.default_rng(41).uniform(-1, 1, (N_FIT, 1))
    S["ia_scaled_bs3x1"] = Spec(
        "ia_scaled_bs3x1", "interaction Bs3 x Bs1 + scaling",
        ia(3, 1, Xsi), _yia, _x1, _x1, score_args=None, confband=False)

    yo = np.random.default_rng(3).integers(0, 5, N_FIT)
    S["polr_x3"] = Spec(
        "polr_x3", "ordinal (Polr, OrdinalBasis)",
        lambda: Polr(optimizer_config=cfg()).fit(yo, X=X),
        lambda r, m: r.integers(0, 5, m), _x3,
        score_args=lambda: ((yo,), {"X": X}), whats=(), confband=False,
        residuals=(), polr=True)
    return S


def fit_quiet(spec: Spec) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spec.fit()


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------


def calls(spec: Spec, model: Any, m: int, seed: int) -> dict[str, Callable[[], Any]]:
    """Public calls on fresh inputs of size m drawn from ``seed``."""
    r = np.random.default_rng(seed)
    out: dict[str, Callable[[], Any]] = {}
    Xn = spec.X_new(r, m)
    Xsn = spec.Xs_new(r, m)
    for w in spec.whats:
        yn = r.uniform(0.05, 0.95, m) if w == "quantile" else spec.y_new(r, m)
        kw: dict[str, Any] = {"what": w}
        if Xn is not None:
            kw["X_new"] = Xn
        if Xsn is not None:
            kw["X_scale_new"] = Xsn
        out[f"predict:{w}"] = (lambda yn=yn, kw=kw: model.predict(yn, **kw))
    sim_kw: dict[str, Any] = {"random_state": seed}
    if Xn is not None:
        sim_kw["X"] = Xn
    if Xsn is not None:
        sim_kw["X_scale"] = Xsn
    if not spec.polr:
        out["simulate"] = lambda: model.simulate(m, **sim_kw)
    if spec.score_args is not None:
        a, k = spec.score_args()
        out["score(train)"] = lambda: model.score(*a, **k)
        # score on new exact data of size m
        yn = spec.y_new(r, m)
        sk: dict[str, Any] = {}
        if spec.path.startswith("interaction"):
            out["score(new)"] = lambda: model.score(yn, Xn)
        else:
            if Xn is not None:
                sk["X"] = Xn
            out["score(new)"] = lambda: model.score(yn, **sk)
    for t in spec.residuals:
        out[f"residuals:{t}"] = (lambda t=t: model.residuals(type=t))
    if spec.confband:
        grid = np.linspace(*_grid_range(spec), m)
        ck: dict[str, Any] = {}
        if Xn is not None:
            ck["X"] = Xn[:1]
        if Xsn is not None:
            ck["X_scale"] = Xsn[:1]
        out["confband:distribution"] = lambda: model.confband(grid, **ck)
    if spec.polr:
        out["predict_proba"] = lambda: model.predict_proba(Xn)
        out["predict_class"] = lambda: model.predict_class(Xn)
    return out


def _grid_range(spec: Spec) -> tuple[float, float]:
    return (-3.9, 3.9) if spec.path.startswith("interaction") else (0.05, 9.95)


# ---------------------------------------------------------------------------
# inserts
# ---------------------------------------------------------------------------


def run_inserts(m: int) -> dict[str, Any]:
    out: dict[str, Any] = {"m": m, "models": {}}
    for name, spec in specs().items():
        clear_caches()
        model = fit_quiet(spec)
        fit_payload = payload()
        fit_counts = counts()
        fit_entries = entry_table()
        rec: dict[str, Any] = {
            "path": spec.path,
            "fit": {"payload": fit_payload, "counts": fit_counts,
                    "entries": fit_entries},
            "calls": {},
        }
        for cname, fn in calls(spec, model, m, seed=101).items():
            clear_caches()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    fn()
                except Exception as exc:  # recorded, not silenced
                    rec["calls"][cname] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
            first = {"counts": counts(), "payload": payload(),
                     "entries": entry_table()}
            reset_counts()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn()
            first["repeat_counts"] = counts()
            rec["calls"][cname] = first
        out["models"][name] = rec
        print(name, file=sys.stderr, flush=True)
    return out


# ---------------------------------------------------------------------------
# retention
# ---------------------------------------------------------------------------

RET_K = 64


def run_retention(ms: tuple[int, ...], orders: tuple[int, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"cells": []}
    base = specs()
    plans: list[tuple[str, int, str]] = []
    for o in orders:
        plans += [("boxcox_x3", o, "distribution"), ("boxcox_x3", o, "density")]
    plans += [("survreg_x3", 6, "distribution"), ("ia_bs4x2", 6, "distribution"),
              ("ia_bs4x2", 6, "density"), ("boxcox_x3", 6, "confband"),
              ("coxph_x3", 6, "score(new)")]
    for name, order, op in plans:
        spec = specs(order)[name] if order != 6 else base[name]
        clear_caches()
        model = fit_quiet(spec)
        fit_keys = {("raw", k) for k in RAW} | {("asm", k) for k in ASM}
        fit_raw = list(RAW.items())
        fit_asm = list(ASM.items())
        for m in ms:
            # every cell starts from the post-fit cache state (same entries,
            # same LRU order); we track whether the fit's entries survive
            RAW.clear()
            ASM.clear()
            for k, v in fit_raw:
                OrderedDict.__setitem__(RAW, k, v)
            for k, v in fit_asm:
                OrderedDict.__setitem__(ASM, k, v)
            gc.collect()
            reset_counts()
            rss0 = PROC.memory_info().rss / MIB
            traj = []
            for k in range(1, RET_K + 1):
                fn = _ret_call(spec, model, op, m, seed=1000 + k)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn()
                p = payload()
                fp = payload(fit_keys)
                traj.append({
                    "k": k, "total_mib": p["total_mib"],
                    "raw_entries": p["raw_entries"], "asm_entries": p["asm_entries"],
                    "shared_mib": p["shared_bytes"] / MIB,
                    "key_mib": (p["raw_key_bytes"] + p["asm_key_bytes"]) / MIB,
                    "fit_entries_alive": sum(1 for x in fit_keys
                                             if (x[0] == "raw" and x[1] in RAW)
                                             or (x[0] == "asm" and x[1] in ASM)),
                    "fit_payload_mib": fp["total_mib"],
                    **counts(),
                })
            rss1 = PROC.memory_info().rss / MIB
            out["cells"].append({
                "model": name, "order": order, "op": op, "m": m,
                "fit_entries": len(fit_keys),
                "rss_before_mib": rss0, "rss_after_mib": rss1,
                "trajectory": traj,
                "entries_at_end": _entry_summary(),
            })
            print(name, order, op, m, f"{traj[-1]['total_mib']:.1f} MiB",
                  file=sys.stderr, flush=True)
    clear_caches()
    return out


def _entry_summary() -> list[dict[str, Any]]:
    agg: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in entry_table():
        key = (row["cache"], row["degree"], tuple(row["shape"]))
        a = agg.setdefault(key, {"cache": row["cache"], "degree": row["degree"],
                                 "shape": row["shape"], "count": 0,
                                 "key_bytes": row["key_bytes"],
                                 "array_bytes": row["array_bytes"]})
        a["count"] += 1
    return list(agg.values())


def _ret_call(spec: Spec, model: Any, op: str, m: int, seed: int) -> Callable[[], Any]:
    r = np.random.default_rng(seed)
    Xn = spec.X_new(r, m)
    if op == "confband":
        # a changing grid of m points at one covariate row
        lo, hi = _grid_range(spec)
        grid = np.sort(r.uniform(lo, hi, m))
        return lambda: model.confband(grid, X=Xn[:1])
    if op == "score(new)":
        yn = spec.y_new(r, m)
        st = r.uniform(size=m) < 0.3
        return lambda: model.score(CensoredData.right_censored(yn, st), X=Xn)
    yn = spec.y_new(r, m)
    kw: dict[str, Any] = {"what": op}
    if Xn is not None:
        kw["X_new"] = Xn
    return lambda: model.predict(yn, **kw)


# ---------------------------------------------------------------------------
# hits
# ---------------------------------------------------------------------------

REPS = 7


def run_hits(ms: tuple[int, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"reps": REPS, "cells": []}
    S = specs()
    plans = [
        ("boxcox_x3", "distribution"), ("boxcox_x3", "density"),
        ("boxcox_x3", "hazard"), ("boxcox_x3", "quantile"),
        ("boxcox_x3", "confband"), ("boxcox_x3", "score(new)"),
        ("coxph_x3", "distribution"), ("mlt_right", "distribution"),
        ("survreg_x3", "distribution"), ("ia_bs4x2", "distribution"),
        ("ia_bs4x2", "density"), ("boxcox_x3@20", "distribution"),
        ("boxcox_x3@20", "density"),
    ]
    for name, op in plans:
        base, _, order = name.partition("@")
        spec = specs(int(order))[base] if order else S[base]
        model = fit_quiet(spec)
        for m in ms:
            for regime in ("same_y_same_x", "same_y_vary_x"):
                if regime == "same_y_vary_x" and spec.X_new(
                        np.random.default_rng(0), 1) is None:
                    continue
                cell = _time_cell(spec, model, op, m, regime)
                out["cells"].append({"model": name, "op": op, "m": m,
                                     "regime": regime, **cell})
                print(name, op, m, regime,
                      f"hit {cell['hit']['median_ms']:.2f} ms  "
                      f"miss {cell['miss']['median_ms']:.2f} ms",
                      file=sys.stderr, flush=True)
    clear_caches()
    return out


def _hit_inputs(spec: Spec, op: str, m: int, rep: int, regime: str
                ) -> Callable[[Any], Any]:
    ry = np.random.default_rng(500)  # y fixed across reps
    rx = np.random.default_rng(600 + (rep if regime == "same_y_vary_x" else 0))
    Xn = spec.X_new(rx, m)
    if op == "confband":
        lo, hi = _grid_range(spec)
        grid = np.linspace(lo, hi, m)
        return lambda mod: mod.confband(grid, X=None if Xn is None else Xn[:1])
    if op == "score(new)":
        yn = spec.y_new(ry, m)
        return lambda mod: mod.score(yn, X=Xn)
    yn = ry.uniform(0.05, 0.95, m) if op == "quantile" else spec.y_new(ry, m)
    kw: dict[str, Any] = {"what": op}
    if Xn is not None:
        kw["X_new"] = Xn
    return lambda mod: mod.predict(yn, **kw)


def _summ(ts: list[float]) -> dict[str, Any]:
    return {"median_ms": 1e3 * statistics.median(ts), "min_ms": 1e3 * min(ts),
            "max_ms": 1e3 * max(ts), "n": len(ts)}


def _time_cell(spec: Spec, model: Any, op: str, m: int, regime: str
               ) -> dict[str, Any]:
    fns = [_hit_inputs(spec, op, m, rep, regime) for rep in range(REPS + 1)]
    warnings.simplefilter("ignore")
    # hit: warm the caches with call 0, then time reps 1..REPS
    clear_caches()
    first_out = fns[0](model)
    reset_counts()
    hit_t = []
    for f in fns[1:]:
        t0 = time.perf_counter()
        f(model)
        hit_t.append(time.perf_counter() - t0)
    hit_counts = counts()
    # forced miss: clear before every call (outside the timed region)
    miss_t = []
    reset_counts()
    miss_out = None
    for f in fns[1:]:
        clear_caches()
        t0 = time.perf_counter()
        miss_out = f(model)
        miss_t.append(time.perf_counter() - t0)
    # bitwise check: the same inputs give the same output hit or miss
    clear_caches()
    fns[0](model)
    again = fns[0](model)
    same = bool(np.array_equal(np.asarray(first_out), np.asarray(again),
                               equal_nan=True))
    p = payload()
    del miss_out
    return {"hit": _summ(hit_t), "miss": _summ(miss_t),
            "hit_counts": hit_counts, "payload_after_mib": p["total_mib"],
            "hit_equals_miss_bitwise": same}


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("inserts", "retention", "hits"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, nargs="*", default=None)
    ap.add_argument("--orders", type=int, nargs="*", default=[6, 20])
    a = ap.parse_args()
    t0 = time.perf_counter()
    res: dict[str, Any] = {"env": env(), "mode": a.mode}
    if a.mode == "inserts":
        res["result"] = run_inserts((a.m or [1000])[0])
    elif a.mode == "retention":
        res["result"] = run_retention(tuple(a.m or (1_000, 10_000, 100_000)),
                                      tuple(a.orders))
    else:
        res["result"] = run_hits(tuple(a.m or (1_000, 10_000, 100_000)))
    res["wall_seconds"] = time.perf_counter() - t0
    res["env"]["load_avg_end"] = list(psutil.getloadavg())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
