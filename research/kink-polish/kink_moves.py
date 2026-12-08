"""#274: how each kink fit moved between two ``identity.py`` runs.

Usage::

    python kink_moves.py "results/id_shift_change_*.jsonl" "results/id_shift_base_*"

Prints every kink fit whose log-likelihood fell (ll is per fit, not per unit
weight), with both verdicts, so a P2-type regression is visible on the
bit-identity corpora too.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_identity import load  # noqa: E402


def main() -> None:
    change, base = load(sys.argv[1]), load(sys.argv[2])
    rows = []
    for k, b in base.items():
        c = change.get(k)
        if c is None or not b["kink_fit"] or b.get("raised") or c.get("raised"):
            continue
        d = float.fromhex(c["ll"]) - float.fromhex(b["ll"])
        rows.append((d, k, b["verdict"], c["verdict"]))
    rows.sort()
    worse = [r for r in rows if r[0] < 0]
    print(f"kink fits: {len(rows)}; ll lower on the change: {len(worse)}")
    for d, k, vb, vc in worse:
        print(f"  {d: .3e}  {k[0]:50s} {k[1]:12s} {vb} -> {vc}")
    better = [r for r in rows if r[0] > 0]
    if better:
        print(f"ll higher: {len(better)}, largest {max(r[0] for r in better):.3e}")


if __name__ == "__main__":
    main()
