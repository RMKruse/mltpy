"""Suite-wide library verdict diff for #247 (ADR 0015).

Inputs are JSONL logs written by ``verdict_log.py`` (a pytest plugin wrapping
``mltpy.optimizer.verify``) on the base tree and on the change, and
optionally the ``cert_log.py`` log, which judges every MFCQ-verified gate
point with the test checker against the independent oracle:

    PYTHONPATH=<base src>:research/mfcq-library-gate VERDICT_LOG=before.jsonl \
        .venv/bin/pytest tests/ -p verdict_log
    PYTHONPATH=src:research/mfcq-library-gate VERDICT_LOG=after.jsonl \
        .venv/bin/pytest tests/ -p verdict_log
    PYTHONPATH=src:research/mfcq-library-gate CERT_LOG=cert.jsonl \
        .venv/bin/pytest tests/ -p cert_log
    .venv/bin/python research/mfcq-library-gate/verdict_diff.py \
        before.jsonl after.jsonl [cert.jsonl]

Points are keyed by (test, sha1 of θ). Points that occur in one run only are
failure retries that no longer run, or tests whose data or seed is drawn
afresh each run (hypothesis, unseeded searches).
"""

import json
import sys
from collections import Counter, defaultdict


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_id(r):
    return r["test"].rsplit(" (", 1)[0]


def index(records, kind):
    out = defaultdict(list)
    for r in records:
        if r.get("kind", "lib") == kind:
            out[(test_id(r), r["theta"])].append(r)
    return out


def main():
    before, after = load(sys.argv[1]), load(sys.argv[2])
    lb, la = index(before, "lib"), index(after, "lib")
    print("library gate calls before / after:", len(before), len(after))
    print(
        "after, by constraint qualification:",
        dict(Counter(r["cq"] for v in la.values() for r in v)),
    )

    # Bit identity: every pre-existing field of a LICQ record seen in both runs.
    changed_licq = 0
    for key in set(lb) & set(la):
        digests = {(r["verdict"], r["reason"], r["digest"]) for r in lb[key]}
        for r in la[key]:
            if r["cq"] == "LICQ" and (r["verdict"], r["reason"], r["digest"]) not in (
                digests
            ):
                changed_licq += 1
    print("LICQ records whose pre-existing fields changed:", changed_licq)
    print("points in the base run only:", len(set(lb) - set(la)))
    only_after = set(la) - set(lb)
    print(
        "points in the change run only:",
        len(only_after),
        "of which not LICQ:",
        sum(any(r["cq"] != "LICQ" for r in la[k]) for k in only_after),
    )

    moved, left_verified = Counter(), 0
    t_min = defaultdict(list)
    for key in set(lb) & set(la):
        vb = {r["verdict"] for r in lb[key]}
        va = {r["verdict"] for r in la[key]}
        if vb == va:
            continue
        if "verified" in vb and "verified" not in va:
            left_verified += 1
        f = key[0].split("::")[0]
        moved[(f, tuple(sorted(vb)), tuple(sorted(va)))] += 1
        t_min[f] += [min(r["t_star"].values()) for r in la[key] if r.get("t_star")]
    print("\npoints whose verdict moved:", sum(moved.values()))
    for (f, vb, va), n in sorted(moved.items()):
        print(
            f"  {n:4d}  {f}  {'/'.join(vb)} -> {'/'.join(va)}  "
            f"min t* = {min(t_min[f]):.3g}"
        )
    print("points that left verified:", left_verified)

    rest = Counter(
        (r["verdict"], r["reason"])
        for v in la.values()
        for r in v
        if r["cq"] != "LICQ" and r["verdict"] != "verified"
    )
    print("\nchange run, non-LICQ records that are not verified:")
    for (verdict, reason), n in rest.most_common():
        print(f"  {n:5d}  {verdict}: {reason}")

    if len(sys.argv) > 3:
        cert = load(sys.argv[3])
        judged = [r for r in cert if "accepted" in r]
        print("\nMFCQ-verified gate records judged by the test checker:", len(judged))
        print("  accepted:", sum(r["accepted"] for r in judged))
        print("  by MFCQ verdict:", dict(Counter(r["mfcq"] for r in judged)))
        print("  distinct points:", len({(test_id(r), r["theta"]) for r in judged}))
        print(
            "  max |t*_library − t*_checker|:",
            max(abs(r["t_star_lib"] - r["t_star_chk"]) for r in judged),
        )
        print("  max gradient disagreement:", max(r["grad_err"] for r in judged))
        print(
            "  not judged:",
            dict(
                Counter(
                    r.get("skip") or r.get("error", "")[:80]
                    for r in cert
                    if "accepted" not in r
                )
            ),
        )


if __name__ == "__main__":
    main()
