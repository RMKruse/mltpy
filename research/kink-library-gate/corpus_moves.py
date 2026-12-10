"""#279: how the kink fits of the two L4 corpora move (recorded, not gated).

    python corpus_moves.py "CHANGE_GLOB" "BASE_GLOB"

Lists every kink fit whose total log-likelihood moves by more than 1e-6 nats,
with the number of candidates each tree scored (fewer on the change: failure
retries that no longer run).
"""

from __future__ import annotations

import glob
import gzip
import json
import sys
from typing import Any


def load(pattern: str) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for path in sorted(glob.glob(pattern)):
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
            for r in map(json.loads, fh):
                if r.get("kink_fit") and not r["raised"]:
                    out[r["case"], r["solver"]] = r
    return out


change, base = load(sys.argv[1]), load(sys.argv[2])
deltas = []
for k in sorted(set(change) & set(base)):
    d = float.fromhex(change[k]["ll"]) - float.fromhex(base[k]["ll"])
    deltas.append(d)
    if abs(d) > 1e-6:
        print(
            f"{k[0]:60s} {k[1]:12s} {d:+.3e} nats, {base[k]['verdict']} -> "
            f"{change[k]['verdict']}, candidates {len(base[k]['candidates'])} -> "
            f"{len(change[k]['candidates'])}"
        )
small = [abs(d) for d in deltas if abs(d) <= 1e-6]
print(f"{len(deltas)} kink fits; {len(small)} move by at most {max(small):.1e} nats")
