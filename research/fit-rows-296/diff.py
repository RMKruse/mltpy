"""Diff two ``fit_log.py`` runs of the suite (before / after #296).

Usage::

    python diff.py BEFORE AFTER [--noise BEFORE_RERUN ...] [--out summary.json]

Per test (the ``PYTEST_CURRENT_TEST`` id), the fits are compared in call
order: a fit whose theta bytes differ is a *theta move*. A move on a fit with
a ``lower`` / ``upper`` bound on a coefficient ``fixed_params`` pins (in
either run) is expected, and must stay within ``rtol = 1e-6``; any other move
is unexpected. Verdicts are compared as per-test multisets, for the fits'
verdicts and for every library-gate call, so a verdict that moved anywhere in
a test shows even when the number of gate calls changed. Tests logged in only
one run (new tests, or tests that ran no fit in one run) are listed apart.

``--noise`` (repeatable) takes further runs of the *before* tree, of the
whole suite or of single tests. A test whose fits or verdicts differ between
the before run and any rerun that logged it is nondeterministic (unseeded
failure retries, hypothesis draws); its moves are listed as noise, not as
failures.

Exit status 1 when a deterministic test has a verdict move, an unexpected
theta move, a bound-and-pin move beyond ``rtol``, or a changed fit count.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np

RTOL = 1e-6

Log = dict[str, dict[str, list[dict[str, Any]]]]


def load(path: str) -> Log:
    out: Log = defaultdict(lambda: {"fit": [], "gate": []})
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            out[rec["test"]][rec["kind"]].append(rec)
    return out


def theta(rec: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(rec["theta"]), dtype=np.float64)


def verdicts(entry: dict[str, list[dict[str, Any]]], kind: str) -> Counter[str]:
    return Counter(str(r["verdict"]) for r in entry[kind])


def same(
    a: dict[str, list[dict[str, Any]]], b: dict[str, list[dict[str, Any]]]
) -> bool:
    """Whether two runs of one test logged the same fits and verdicts."""
    return (
        [r["theta"] for r in a["fit"]] == [r["theta"] for r in b["fit"]]
        and verdicts(a, "fit") == verdicts(b, "fit")
        and verdicts(a, "gate") == verdicts(b, "gate")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--noise", action="append", default=[])
    parser.add_argument("--out")
    args = parser.parse_args()

    before, after = load(args.before), load(args.after)
    reruns = [load(path) for path in args.noise]
    common = sorted(set(before) & set(after))
    noisy = {
        t
        for t in common
        if any(t in rerun and not same(before[t], rerun[t]) for rerun in reruns)
    }
    summary: dict[str, Any] = {
        "tests_before": len(before),
        "tests_after": len(after),
        "tests_common": len(common),
        "only_before": sorted(set(before) - set(after)),
        "only_after": sorted(set(after) - set(before)),
        "noisy_tests": sorted(noisy),
        "noisy_tests_moved": [],
        "fits_compared": 0,
        "fits_identical": 0,
        "gate_calls_before": sum(len(v["gate"]) for v in before.values()),
        "gate_calls_after": sum(len(v["gate"]) for v in after.values()),
        "verdict_moves": [],
        "fit_count_changed": [],
        "unexpected_theta_moves": [],
        "bound_and_pin_fits": 0,
        "bound_and_pin_moves": [],
        "bound_and_pin_beyond_rtol": [],
    }
    for test in common:
        b, a = before[test], after[test]
        if test in noisy:
            if not same(b, a):
                summary["noisy_tests_moved"].append(test)
            continue
        for kind in ("fit", "gate"):
            if verdicts(b, kind) != verdicts(a, kind):
                summary["verdict_moves"].append(
                    {
                        "test": test,
                        "kind": kind,
                        "before": verdicts(b, kind),
                        "after": verdicts(a, kind),
                    }
                )
        if len(b["fit"]) != len(a["fit"]):
            summary["fit_count_changed"].append(
                {"test": test, "before": len(b["fit"]), "after": len(a["fit"])}
            )
            continue
        for i, (rb, ra) in enumerate(zip(b["fit"], a["fit"], strict=True)):
            summary["fits_compared"] += 1
            flagged = bool(rb.get("bound_and_pin") or ra.get("bound_and_pin"))
            summary["bound_and_pin_fits"] += flagged
            if rb["theta"] == ra["theta"]:
                summary["fits_identical"] += 1
                continue
            tb, ta = theta(rb), theta(ra)
            comparable = tb.shape == ta.shape
            diff = {
                "test": test,
                "fit": i,
                "solver": ra.get("solver"),
                "max_abs": float(np.max(np.abs(tb - ta))) if comparable else None,
                "max_rel": float(
                    np.max(np.abs(tb - ta) / np.maximum(np.abs(tb), 1e-300))
                )
                if comparable
                else None,
            }
            if not flagged:
                summary["unexpected_theta_moves"].append(diff)
                continue
            summary["bound_and_pin_moves"].append(diff)
            if not comparable or not np.allclose(ta, tb, rtol=RTOL, atol=0):
                summary["bound_and_pin_beyond_rtol"].append(diff)

    text = json.dumps(summary, indent=1, default=dict)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    counts = {k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()}
    print(json.dumps(counts, indent=1), file=sys.stderr)
    failed = (
        summary["verdict_moves"]
        or summary["unexpected_theta_moves"]
        or summary["bound_and_pin_beyond_rtol"]
        or summary["fit_count_changed"]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
