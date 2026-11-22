"""Compare suite probe logs before and after the per-attempt polish (#228).

Usage:

    python research/auglag-per-attempt-polish/compare.py \
        before1.jsonl before2.jsonl after1.jsonl after2.jsonl out.json

Each log comes from ``suite_probe.py``. The two runs of each tree identify
fits whose outcome varies from run to run (hypothesis data, or a fresh
``random_state="auto"`` seed for the failure retries); those are listed
separately and left out of the point comparison. Every other fit is matched
on ``(nodeid, index)``.

Gate class: 0 verified, 1 finite and feasible but not verified, 2 raised
"no finite, feasible candidate". A fit raising anything else is an
intended error test and reported by its exception.
"""

import json
import sys
from collections import Counter


def load(path):
    return {(r["nodeid"], r["index"]): r for r in map(json.loads, open(path))}


def outcome(r):
    return (r.get("raised"), r.get("verdict"), r.get("theta"))


def gate_class(r):
    raised = r.get("raised")
    if raised:
        return 2 if "no finite, feasible candidate" in raised else f"raised: {raised}"
    return 0 if r.get("verdict") == "verified" else 1


def auglag(r):
    return r is not None and r["solver"] == "auglag"


def totals(run):
    fits = [r for r in run.values() if auglag(r)]
    on = [r for r in fits if r["polish"]]
    return {
        "auglag_fits": len(fits),
        "polish_on": len(on),
        "polishes": sum(r["polishes"] for r in fits),
        "polish_converged": sum(r["polish_converged"] for r in fits),
        "polish_accepted": sum(r["polish_accepted"] for r in fits),
        "polish_seconds": sum(r["polish_seconds"] for r in fits),
        "fit_seconds": sum(r["seconds"] for r in fits),
        "attempts": sum(r["attempts"] for r in fits),
        "failure_retries": sum(r.get("n_restarts", 0) for r in fits),
        "fits_with_retries": sum(r.get("n_restarts", 0) > 0 for r in fits),
        "raised_no_candidate": sum(gate_class(r) == 2 for r in fits),
        "verified": sum(gate_class(r) == 0 for r in fits),
        "unverified": sum(gate_class(r) == 1 for r in fits),
    }


def main(b1, b2, a1, a2, out):
    before, before2, after, after2 = map(load, (b1, b2, a1, a2))
    keys = sorted(set(before) | set(after))
    noisy = sorted(
        k
        for k in keys
        if (k in before and outcome(before[k]) != outcome(before2.get(k, {})))
        or (k in after and outcome(after[k]) != outcome(after2.get(k, {})))
    )
    noisy_auglag = [k for k in noisy if auglag(before.get(k)) or auglag(after.get(k))]
    unmatched = [k for k in keys if (k in before) != (k in after)]
    transitions = Counter()
    changes, newly_raised, worse = [], [], []
    for k in keys:
        if k in noisy or k in unmatched:
            continue
        b, a = before[k], after[k]
        if not (auglag(b) or auglag(a)):
            continue
        cb, ca = gate_class(b), gate_class(a)
        if isinstance(cb, str) or isinstance(ca, str):
            # An intended error test: report whether it raised the same error.
            same = "same" if cb == ca else "different"
            transitions[f"error -> error ({same})"] += 1
            continue
        transitions[f"{cb} -> {ca}"] += 1
        if ca == 2 and cb != 2:
            newly_raised.append(k)
        if isinstance(cb, int) and isinstance(ca, int) and ca > cb:
            worse.append(k)
        if b.get("theta") != a.get("theta"):
            tb, ta = b.get("theta"), a.get("theta")
            step = (
                max(abs(x - y) for x, y in zip(tb, ta, strict=True))
                if tb is not None and ta is not None
                else None
            )
            scale = max(abs(x) for x in tb) if tb else None
            changes.append(
                {
                    "nodeid": k[0],
                    "index": k[1],
                    "class": [cb, ca],
                    "max_abs_dtheta": step,
                    "max_abs_theta": scale,
                    "dloglik": None
                    if "log_likelihood" not in a or "log_likelihood" not in b
                    else a["log_likelihood"] - b["log_likelihood"],
                    "n_restarts": [b.get("n_restarts"), a.get("n_restarts")],
                    "selected": [b.get("selected"), a.get("selected")],
                    "attempts": [b.get("attempts"), a.get("attempts")],
                    "polish": a["polish"],
                }
            )
    matched = [k for k in keys if k not in unmatched]
    report = {
        "totals": {
            "before": totals(before),
            "before_rerun": totals(before2),
            "after": totals(after),
            "after_rerun": totals(after2),
            # Fits present in both trees (the new tests' fits left out).
            "before_matched": totals({k: before[k] for k in matched}),
            "after_matched": totals({k: after[k] for k in matched}),
        },
        "run_to_run_varying_auglag_fits": [list(k) for k in noisy_auglag],
        "unmatched": [list(k) for k in unmatched],
        "class_transitions": dict(transitions),
        "newly_raised": [list(k) for k in newly_raised],
        "worse_class": [list(k) for k in worse],
        "selected_point_changes": changes,
    }
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report["totals"], indent=1))
    print("run-to-run varying auglag fits:", len(noisy_auglag))
    print("unmatched (new tests):", len(unmatched))
    print("class transitions:", dict(transitions))
    print("newly raised:", report["newly_raised"])
    print("worse class:", report["worse_class"])
    print(f"{len(changes)} selected-point changes (largest |dθ| first):")

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    for c in sorted(changes, key=lambda c: -(c["max_abs_dtheta"] or 0.0)):
        print(
            f"  dθ={fmt(c['max_abs_dtheta'], '.1e')} "
            f"|θ|={fmt(c['max_abs_theta'], '.1e')} "
            f"dloglik={fmt(c['dloglik'], '.1e')} class={c['class']} "
            f"retries={c['n_restarts']} selected={c['selected']} "
            f"{c['nodeid']}#{c['index']}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:6])
