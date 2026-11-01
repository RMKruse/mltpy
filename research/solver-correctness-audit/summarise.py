"""Summarise results.json into matrix.md (and a console digest).

.venv/bin/python research/solver-correctness-audit/summarise.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOLVERS = ("auglag", "slsqp", "trust-constr")
SYM = {"accepted": "A", "rejected": "R", "inconclusive": "I"}


def num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) else float("nan")


def cell(r: dict[str, Any]) -> str:
    if r["outcome"] != "returned":
        return "timeout" if r["outcome"] == "timeout" else "exc"
    raw = "✓" if r["converged"] else "✗"
    v = SYM[r["final"]["verdict"]]
    extra = ""
    if r.get("better_attempt_discarded"):
        extra += "†"
    if r["n_restarts"]:
        extra += f"r{r['n_restarts']}"
    return raw + v + extra


def main() -> None:
    data = json.loads((HERE / "results.json").read_text())
    recs = data["records"]
    cov = [r for r in recs if r["start"] == "package default"]
    starts = [r for r in recs if r["start"] != "package default"]
    lines = [
        "# Solver/path validity matrix (#174)",
        "",
        "Cell = raw solver status (✓ converged / ✗ not) + independent verdict "
        "(A accepted / R rejected / I inconclusive) under the #172 gates; "
        "`rN` = N restart attempts used; † = an earlier attempt was independently "
        "accepted but a different one was returned. R0 = `max_restarts=0`, "
        "R3 = package default (3). `random_state=0`, package default start.",
        "",
        "| case | " + " | ".join(f"{s} R{k}" for s in SOLVERS for k in (0, 3)) + " |",
        "|---|" + "---|" * 6,
    ]
    by_case: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for r in cov:
        by_case[r["case"]][(r["solver"], r["restarts"])] = r
    for case, cells in by_case.items():
        row = [
            cell(cells[(s, k)]) if (s, k) in cells else "—"
            for s in SOLVERS
            for k in (0, 3)
        ]
        lines.append(f"| `{case}` | " + " | ".join(row) + " |")
    # Confusion per solver and restart budget.
    lines += ["", "## Raw status versus independent verdict", "",
              "| solver | budget | ✓A | ✓R (false success) | ✓I | ✗A (false failure) | ✗R | ✗I | other |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in SOLVERS:
        for k in (0, 3):
            c = Counter(cell(r)[:2] if r["outcome"] == "returned" else "other"
                        for r in cov if r["solver"] == s and r["restarts"] == k)  # fmt: skip
            lines.append(f"| {s} | R{k} | " + " | ".join(
                str(c.get(x, 0)) for x in ("✓A", "✓R", "✓I", "✗A", "✗R", "✗I", "other")) + " |")  # fmt: skip
    # Restart behaviour.
    lines += ["", "## Restart selection (R3 runs)", ""]
    for r in cov:
        if r["restarts"] != 3 or r["outcome"] != "returned":
            continue
        att = r["attempts"]
        if len(att) <= 1 and not r.get("better_attempt_discarded"):
            continue
        desc = ", ".join(
            f"{'✓' if a.get('success') else '✗'}{SYM.get(a.get('verdict'), '?')}"
            f"(viol {num(a.get('primal_viol')):.1e}, F {num(a.get('F_ind')):.9f})"
            for a in att
        )
        lines.append(f"- `{r['case']}` {r['solver']}: attempts {desc}; returned attempt "
                     f"{r['chosen_attempt']}, final {cell(r)}")  # fmt: skip
    # Five-start diagnostic.
    lines += ["", "## Five-start diagnostic (zero internal restarts)", "",
              "| case | solver | starts: status+verdict | accepted F range |", "|---|---|---|---|"]  # fmt: skip
    grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in starts:
        grp[(r["case"], r["solver"])].append(r)
    for (case, s), rs in grp.items():
        cells = " ".join(cell(r) if r["outcome"] != "not run" else "n/r" for r in rs)
        fa = [
            r["final"]["F_ind"]
            for r in rs
            if r.get("final", {}).get("verdict") == "accepted"
        ]
        rng = f"{min(fa):.9f} – {max(fa):.9f}" if fa else "none accepted"
        lines.append(f"| `{case}` | {s} | {cells} | {rng} |")
    # Reasons.
    lines += ["", "## Non-accepted reasons (coverage pass)", ""]
    for r in cov:
        if r["outcome"] == "returned" and r["final"]["verdict"] != "accepted":
            f = r["final"]
            lines.append(
                f"- `{r['case']}` {r['solver']} R{r['restarts']}: {f['verdict']} — "
                f"{'; '.join(f.get('reasons', []))}; grad_err {f.get('grad_err_max')}, "
                f"dF(lib vs ind) {f.get('same_param_dF')}, msg: {r['message'][:110]}"
            )
    (HERE / "matrix.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
