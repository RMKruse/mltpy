"""Tabulate ``results.json`` against the frozen #189 records.

For each case, the gap is the returned mean NLL minus the best mean NLL among
every accepted point: this run's and the #189 accepted points, re-evaluated
with the library objective. Writes ``summary.md``.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import run as R  # noqa: E402

from mltpy import BernsteinBasis  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402

OLD = ROOT / "research/trust-constr-scaled-convergence/results"


def mean_nll(case, theta):
    rows, offset, n, seed = case
    y, X, Xs, off = R.design(rows, offset, n, seed)
    basis = BernsteinBasis(R.ORDER, (0.0, float(y.max()) * 1.01))
    v = negative_log_likelihood(
        np.asarray(theta),
        basis,
        y,
        X=X,
        scaling=Xs,
        offset=off,
        base_distribution="exponential",
    )
    return float(v) / n


def main():
    ev = json.loads((HERE / "results.json").read_text())
    by_case: dict[tuple, list] = {}
    for r in ev["records"]:
        by_case.setdefault(tuple(r["job"][:4]), []).append(r)
    lines = [
        "| case | fit | outcome | wall s | RSS MiB | accepted | strict | MFCQ "
        "| converged | gap to best (mean NLL) | #189 verdict |",
        "|---|---|---|---:|---:|---|---|---|---|---:|---|",
    ]
    counts: Counter = Counter()
    for case, recs in by_case.items():
        name = "{}_{}_n{}_s{}".format(*case)
        old = json.loads((OLD / f"{name}.json").read_text())
        old_fits = {f["fit"]: f for f in old["fits"]}
        best = min(
            [r["mean_nll"] for r in recs if r.get("accepted")]
            + [
                mean_nll(case, f["theta"])
                for f in old["fits"]
                if f.get("final_common_anchor", {}).get("verdict") == "accepted"
            ]
        )
        for r in recs:
            label = r["job"][4]
            oldkey = {"tc_R0": "tc_sparse_R0", "tc_R3": "tc_sparse_R3"}.get(
                label, label
            )
            oldv = old_fits[oldkey].get("final_common_anchor", {}).get("verdict", "-")
            gap = r["mean_nll"] - best if "mean_nll" in r else float("nan")
            counts[(label, r.get("accepted"), r.get("converged"))] += 1
            lines.append(
                f"| {name} | {label} | {r['outcome']} | {r['wall_s']:.1f} "
                f"| {r['peak_rss_mib']:.0f} | {r.get('accepted')} "
                f"| {r.get('strict')} | {r.get('mfcq')} | {r.get('converged')} "
                f"| {gap:.2e} | {oldv} |"
            )
    lines += ["", "| fit | accepted | converged | count |", "|---|---|---|---:|"]
    lines += [
        f"| {k[0]} | {k[1]} | {k[2]} | {v} |"
        for k, v in sorted(counts.items(), key=str)
    ]
    lines += ["", *out_of_matrix()]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def out_of_matrix():
    """Counts per solver, rows and data, and the gap to each design's best."""
    ev = json.loads((HERE / "out_of_matrix_results.json").read_text())
    designs: dict[tuple, dict] = {}
    for r in ev["records"]:
        designs.setdefault(tuple(r["job"][:8]), {})[r["job"][8]] = r
    counts: Counter = Counter()
    worst: dict[str, float] = {}
    for d in designs.values():
        best = min(r["mean_nll"] for r in d.values() if r.get("accepted"))
        for solver, r in d.items():
            key = (solver, r["job"][0], r["job"][6], r["outcome"], r.get("accepted"))
            counts[key] += 1
            worst[solver] = max(worst.get(solver, 0.0), r["mean_nll"] - best)
    misses = Counter(
        (r["job"][0], r["job"][1], r["job"][6])
        for d in designs.values()
        for r in d.values()
        if not r.get("accepted")
    )
    out = [
        f"Out-of-matrix set: {len(designs)} designs, "
        f"{sum(not any(r.get('accepted') for r in d.values()) for d in designs.values())}"
        " with no accepted point.",
        "",
        "| solver | rows | data | outcome | accepted | fits |",
        "|---|---|---|---|---|---:|",
        *(f"| {' | '.join(map(str, k))} | {v} |" for k, v in sorted(counts.items())),
        "",
        "| solver | worst gap to the design's best accepted mean NLL |",
        "|---|---:|",
        *(f"| {s} | {g:.2e} |" for s, g in sorted(worst.items())),
        "",
        "| unaccepted: rows | order | data | fits |",
        "|---|---|---|---:|",
        *(f"| {' | '.join(map(str, k))} | {v} |" for k, v in sorted(misses.items())),
        "",
        "converged=True on an unaccepted point: "
        + str(
            sum(
                r.get("converged") and not r.get("accepted")
                for d in designs.values()
                for r in d.values()
            )
        ),
        f"Max wall {max(r['wall_s'] for r in ev['records']):.1f} s, "
        f"max RSS {max(r['peak_rss_mib'] for r in ev['records']):.0f} MiB.",
    ]
    return out


if __name__ == "__main__":
    main()
