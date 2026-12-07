"""#265: the designs behind the failed criteria, per route.

    python details.py results/holdout_*.jsonl > results/details.md

For every untruncated kink design where BFGS is more than 1e-4 worse than the
Hessian route (U3), and every truncated kink design where ``verified`` moves
(T5): each route's F gap above the lowest route, its library verdict and the
number of positive-weight exact rows on the kink at its point.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "laplace-shift-trust-constr-hessian"))
from compare import F, fmt, load, verified  # noqa: E402  (#259)

ROUTES = ("hess", "bfgs", "auglag", "slsqp")


def row(k: str, rs: dict[str, Any]) -> str:
    lo = min(F(rs[r]) for r in ROUTES)
    cells = []
    for r in ROUTES:
        x = rs[r]
        kink = x.get("checker", {}).get("on_kink")
        cells.append(f"{fmt(F(x) - lo)} {x.get('verdict')} ({kink})")
    return f"| {k} | " + " | ".join(cells) + " |"


def main() -> None:
    by = load(sys.argv[1:])
    head = "| design | " + " | ".join(ROUTES) + " |\n|---|" + "---|" * len(ROUTES)
    print(
        "Each cell: F gap above the lowest route, library verdict (exact rows on the kink)."
    )
    print(
        "\n## U3: untruncated kink designs where BFGS is > 1e-4 worse than the Hessian\n"
    )
    print(head)
    for k, rs in sorted(by.items()):
        if rs["hess"]["has_exact"] and not rs["hess"]["truncated"]:
            if F(rs["bfgs"]) - F(rs["hess"]) > 1e-4:
                print(row(k, rs))
    print(
        "\n## T5: truncated kink designs where `verified` moves between hess and bfgs\n"
    )
    print(head)
    for k, rs in sorted(by.items()):
        if rs["hess"]["has_exact"] and rs["hess"]["truncated"]:
            if verified(rs["hess"]) != verified(rs["bfgs"]):
                print(row(k, rs))


if __name__ == "__main__":
    main()
