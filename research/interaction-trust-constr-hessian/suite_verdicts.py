"""Per-test verdict comparison of two ``verdict_log.py`` runs (#255).

θ hashes change at the last bit when the route changes, so points cannot be
keyed by θ as in ``research/mfcq-library-gate/verdict_diff.py``. Instead each
test's multiset of (kind, verdict) is compared.

    python suite_verdicts.py before.jsonl after.jsonl
"""

from __future__ import annotations

import collections
import json
import sys


def load(path: str) -> dict[str, collections.Counter[tuple[str, str]]]:
    out: dict[str, collections.Counter[tuple[str, str]]] = collections.defaultdict(
        collections.Counter
    )
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            out[r["test"]][(r["kind"], str(r.get("verdict")))] += 1
    return out


def main() -> None:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    total = collections.Counter()
    for side, d in (("before", before), ("after", after)):
        for c in d.values():
            for k, n in c.items():
                total[(side, *k)] += n
    for k in sorted(total):
        print(k, total[k])
    print()
    changed = [t for t in sorted(set(before) | set(after)) if before.get(t) != after.get(t)]
    print(f"{len(changed)} tests whose verdict multiset differs:")
    for t in changed:
        print(f"- {t}\n    before {dict(before.get(t, {}))}\n    after  {dict(after.get(t, {}))}")


if __name__ == "__main__":
    main()
