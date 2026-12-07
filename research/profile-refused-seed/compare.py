"""Compare two runs of implementation.py (#266).

Usage: python compare.py <before.json> <after.json>
"""

import json
import sys

import numpy as np

before = json.load(open(sys.argv[1]))
after = json.load(open(sys.argv[2]))
for scaled in (False, True):
    tag = "scaled (refused)" if scaled else "unscaled (ridged)"
    rows = [r for r in after if r["scaled"] == scaled]
    cis = [np.array(r["ci"], dtype=float) for r in rows]
    cross = max(float(np.nanmax(np.abs(c - cis[0]))) for c in cis[1:])
    print(f"{tag}: cross-solver max |diff| {cross:.2g}")
    for r, c in zip(rows, cis):
        b = next(
            x for x in before if x["scaled"] == scaled and x["solver"] == r["solver"]
        )
        nonfinite = [j for j in range(c.shape[0]) if not np.isfinite(c[j]).all()]
        ridge = [w for w in r["profile_warnings"] if "not invertible" in w]
        line = (
            f"  {r['solver']}: verdict {r['verdict']}, refits {r['refits']} "
            f"(before {b['refits']}), {r['seconds']} s, non-finite rows {nonfinite}, "
            f"ridge warnings {len(ridge)}"
        )
        if b["ci"] is not None:
            d = float(np.nanmax(np.abs(c - np.array(b["ci"], dtype=float))))
            line += f", max |diff| vs before {d:.2g}"
        else:
            line += f", before: raised ({b['error'][:40]}...)"
        print(line)
