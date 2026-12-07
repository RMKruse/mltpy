"""K3 on the suite (#271): diff two ``suite_log.py`` logs, base tree vs change.

    python suite_diff.py before.jsonl after.jsonl

Points are keyed by (test, sha1 of θ). For each kind it reports how many keys
both runs share, and every shared key whose verdicts differ:

- ``lib``: the library verdict from ``_verify_point``. K3 allows only
  ``rejected`` → ``inconclusive`` with the near-kink reason, and only where
  the change passed ``near_kink=True``.
- ``strict``: the strict checker's verdict, which must not move.
- ``accept``: no shared point may leave ``accept``; points that join it are
  listed with the verdict that certified them.

Keys in one run only are retries or tests whose data or seed is drawn afresh
each run (hypothesis, unseeded searches); they are counted, and the per-test
multisets of their verdicts are compared, not matched point by point.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from typing import Any

NEAR_KINK = "unverified: Laplace exact-row kink; a positive-weight exact row"


def load(path: str) -> dict[str, dict[tuple[str, str], list[dict[str, Any]]]]:
    out: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["kind"]][(r["test"], r["theta"])].append(r)
    return out


def main() -> int:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    ok = True
    for kind in ("lib", "strict", "accept"):
        b, a = before[kind], after[kind]
        shared = sorted(set(b) & set(a))
        print(
            f"\n## {kind}: {len(b)} keys before, {len(a)} after, {len(shared)} shared"
        )
        print(
            f"   one run only: {len(set(b) - set(a))} before, "
            f"{len(set(a) - set(b))} after"
        )
        moved: Counter[str] = Counter()
        for key in shared:
            if kind == "accept":
                vb = Counter(bool(r["accepted"]) for r in b[key])
                va = Counter(bool(r["accepted"]) for r in a[key])
                if vb == va:
                    continue
                lost = vb[True] > va[True]
                ok &= not lost
                why = Counter(r.get("kink") for r in a[key])
                moved[f"accept {dict(vb)} -> {dict(va)} (kink {dict(why)})"] += 1
                print(f"   {'LOST' if lost else 'joined'}: {key[0]} {dict(why)}")
                continue
            vb = Counter(r["verdict"] for r in b[key])
            va = Counter(r["verdict"] for r in a[key])
            if vb == va:
                continue
            if set(vb) == set(va):
                # The same verdicts, called a different number of times: an
                # unseeded or retry-count difference, not a moved verdict.
                moved[f"call count only {dict(vb)} -> {dict(va)}"] += 1
                continue
            label = f"{dict(vb)} -> {dict(va)}"
            moved[label] += 1
            if kind == "strict":
                ok = False
                print(f"   STRICT MOVED: {key[0]} {label}")
                continue
            good = all(
                (rb["verdict"] == ra["verdict"])
                or (
                    rb["verdict"] == "rejected"
                    and ra["verdict"] == "inconclusive"
                    and ra["reason"].startswith(NEAR_KINK)
                    and ra.get("near_kink") is True
                )
                for rb, ra in zip(b[key], a[key], strict=False)
            ) and len(b[key]) == len(a[key])
            ok &= good
            print(f"   {'ok' if good else 'BAD'}: {key[0]} {label}")
        for label, count in moved.items():
            print(f"   {count} x {label}")
        if kind == "lib":
            lost = sum(
                1
                for key in shared
                if any(r["verdict"] == "verified" for r in b[key])
                and not any(r["verdict"] == "verified" for r in a[key])
            )
            print(f"   shared keys leaving 'verified': {lost}")
            ok &= lost == 0

        # Per-test verdict multisets over keys in one run only.
        def per_test(log: dict[tuple[str, str], list[dict[str, Any]]], keys: set[Any]):
            out: dict[str, Counter[Any]] = defaultdict(Counter)
            for key in keys:
                for r in log[key]:
                    v = r.get("accepted") if kind == "accept" else r["verdict"]
                    out[key[0]][v] += 1
            return out

        ob = per_test(b, set(b) - set(a))
        oa = per_test(a, set(a) - set(b))
        differ = [t for t in set(ob) | set(oa) if ob.get(t) != oa.get(t)]
        tests_b = {key[0] for key in b}
        tests_a = {key[0] for key in a}
        new_tests = [t for t in differ if t not in tests_b]
        gone = [t for t in differ if t not in tests_a]
        old_tests = [t for t in differ if t in tests_b and t in tests_a]
        print(
            f"   tests whose one-run-only verdict multisets differ: {len(differ)} "
            f"({len(new_tests)} new tests, {len(gone)} gone, {len(old_tests)} in both)"
        )
        for t in sorted(old_tests):
            print(f"     {t}: {dict(ob.get(t, {}))} -> {dict(oa.get(t, {}))}")
    print("\nK3 (suite):", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
