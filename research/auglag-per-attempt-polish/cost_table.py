"""Tabulate ``cost.py`` before/after records as Markdown (#228).

Usage:

    python research/auglag-per-attempt-polish/cost_table.py \
        results/cost_before.json results/cost_after.json
"""

import json
import statistics
import sys


def fmt(rec):
    if "error" in rec and "verdict" not in rec:
        return "raises", "-", "-", "-"
    return (
        rec["verdict"],
        f"{rec['F']:.10f}",
        str(rec["n_restarts"]),
        f"{rec['polishes']} ({rec['polish_seconds']:.2f} s)",
    )


before = {r["case"]: r for r in json.load(open(sys.argv[1]))}
after = {r["case"]: r for r in json.load(open(sys.argv[2]))}
print(
    "| case | time before → after (median of 3, s) | verdict | F | failure "
    "retries | polishes (time) | max abs Δθ |"
)
print("|---|---|---|---|---|---|---|")
for case, b in before.items():
    a = after[case]
    tb, ta = statistics.median(b["seconds"]), statistics.median(a["seconds"])
    vb, fb, rb, pb = fmt(b)
    va, fa, ra, pa = fmt(a)
    if "theta" in b and "theta" in a:
        step = max(abs(x - y) for x, y in zip(b["theta"], a["theta"], strict=True))
        dtheta = f"{step:.1e}"
    else:
        dtheta = "-"

    def pair(x, y):
        return x if x == y else f"{x} → {y}"

    print(
        f"| {case} | {tb:.2f} → {ta:.2f} ({ta / tb - 1:+.0%}) | {pair(vb, va)} | "
        f"{pair(fb, fa)} | {pair(rb, ra)} | {pb} → {pa} | {dtheta} |"
    )
