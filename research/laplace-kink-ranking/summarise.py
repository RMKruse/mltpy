"""#267: summarise ``results/candidates.jsonl`` and ``results/kink_status.jsonl``.

Usage: ``python research/laplace-kink-ranking/summarise.py``
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stratum(r: dict) -> str:
    if r["truncated"]:
        return "truncated"
    return "untruncated, scaled" if r["scaled"] else "untruncated, unscaled"


def span(ks: list[dict]) -> str:
    h = [k["lo_min_h"] for k in ks]
    return f" (min |h| {min(h):.2g} to {max(h):.2g})"


def main() -> None:
    rows = [json.loads(x) for x in open(HERE / "results/candidates.jsonl")]
    rows = [r for r in rows if "calls" in r]
    table: dict = defaultdict(Counter)
    for r in rows:
        st = table[(stratum(r), r["route"])]
        st["fits"] += 1
        if r["raised"]:
            st["raised"] += 1
            continue
        st["verified"] += r["verdict"] == "verified"
        usable = [nll for nll, c, _ in r["calls"] if c < 2]
        if usable and r["F"] - min(usable) > 1e-6:
            st["above held candidate"] += 1
            st["of which verified"] += r["verdict"] == "verified"
    print("| stratum | solver | fits | verified ", end="")
    print("| returned > 1e-6 above a held candidate |")
    print("|---|---|---|---|---|")
    for (s, route), st in sorted(table.items()):
        print(
            f"| {s} | {route} | {st['fits']} | {st['verified']} | "
            f"{st['above held candidate']} (verified: {st['of which verified']}) |"
        )
    ks = [json.loads(x) for x in open(HERE / "results/kink_status.jsonl")]
    gaps = sorted(k["gap"] for k in ks)
    known = [k for k in ks if k["lo_on_kink"] is not None]
    on = [k for k in known if k["lo_on_kink"] > 0]
    off = [k for k in known if k["lo_on_kink"] == 0]
    print()
    print(f"affected fits: {len(ks)}; gap {gaps[0]:.2g} to {gaps[-1]:.2g}", end="")
    print(" per unit weight")
    print(f"lowest candidate measured: {len(known)}; on the kink: {len(on)}", end="")
    print(span(on))
    routes = Counter(k["route"] for k in off)
    print(f"off the kink: {len(off)}, routes {dict(routes)}", end="")
    print(span(off))
    print(f"lowest candidate classes: {Counter(k['lo_reason'] for k in ks)}")
    ret = [k["ret_min_h"] for k in ks if k["ret_min_h"] is not None]
    print(f"returned points: min |h| >= {min(ret):.2g}")


if __name__ == "__main__":
    main()
