"""#277: the kink certificate's gradient gap, Richardson (before) vs complex step.

    python compare.py "BEFORE_GLOB" "AFTER_GLOB"
    python compare.py --gate "BEFORE_GLOB" "AFTER_GLOB"

Both globs are records of the same fits, judged by the test checker before and
after the change. ``research/kink-roundoff/rejudge.py`` checks the replays and
lists every moved verdict; this script adds the gap ``grad_err_max`` at every
judged kink point (largest over the thresholds, with the oracle's sign, so a
row whose library sign rounds the other way shows its full ``2 w|∇h|/W``), and
the points still ``not certified`` with their reasons.

``--gate`` reads runs of ``research/kink-library-gate/prototype.py`` and
tabulates the prototype's library verdict against the checker's acceptance at
the returned point.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_spec = importlib.util.spec_from_file_location(
    "rejudge", Path(__file__).resolve().parents[1] / "kink-roundoff/rejudge.py"
)
assert _spec is not None and _spec.loader is not None
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

# A gap above this is a sign flip on a roundoff row, not a derivative error.
SIGN = 1e-5


def gaps(runs: dict[Any, dict[str, Any]], point: str) -> dict[Any, float]:
    out = {}
    for key, rec in runs.items():
        err = [e for e in (rec.get(point) or {}).get("grad_err_max") or [] if e]
        if err:
            out[key] = max(err)
    return out


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--gate"]
    before, after = R.load(args[0]), R.load(args[1])
    if "--gate" in sys.argv:
        same = sum(before[k]["sha"] == after[k]["sha"] for k in before)
        print(f"fits: {len(before)}; same returned θ: {same}")
        for name, runs in (("before", before), ("after", after)):
            table = Counter(
                (r["verdict"], bool((r.get("returned") or {}).get("accepted")))
                for r in runs.values()
            )
            print(name, "(library verdict, checker accepted):", dict(table))
        return
    sys.argv = [sys.argv[0], *args]
    R.main()
    for point in ("returned", "low"):
        for name, runs in (("before", before), ("after", after)):
            g = gaps(runs, point)
            small = {k: v for k, v in g.items() if v <= SIGN}
            print(
                f"\n{point} {name}: {len(g)} judged kink points, "
                f"{len(g) - len(small)} with a sign flip; of the rest, largest gap "
                f"{max(small.values()):.1e}, {sum(v > 1e-7 for v in small.values())} "
                "above 1e-7"
            )
            why = Counter(
                (r["solver"], "; ".join(r[point]["kink_reasons"]))
                for r in runs.values()
                if (r.get(point) or {}).get("kink") == "not certified"
            )
            for key, n in sorted(why.items()):
                print(f"  {n:3} not certified {key}")


if __name__ == "__main__":
    main()
