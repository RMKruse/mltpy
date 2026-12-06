"""Summarise results/grid.jsonl from measure.py (#255) as Markdown tables."""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Any

F_TOL = 1e-4  # distinct-objective threshold on F (mean-weight NLL)
F_FINE = 1e-9


def load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env: dict[str, Any] = {}
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "env" in r:
            env = r["env"]
        else:
            rows.append(r)
    return env, rows


def key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (r["oy"], r["ox"], r["n"], r["scaled"], r["weighted"], r["dist"])


def main() -> None:
    env, rows = load(Path(sys.argv[1]))
    by: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in rows:
        by[key(r)][r["route"]] = r
    by = {k: v for k, v in by.items() if len(v) == 3}  # complete configurations
    out: list[str] = [f"Environment: `{json.dumps(env)}`", ""]
    n_cfg = len(by)
    out.append(f"{n_cfg} configurations, {len(rows)} fits.\n")

    # 1. Library verdicts and checker acceptance per route and distribution.
    out.append("## Library verdict / test-checker acceptance (per base, 32 configurations each)\n")
    out.append("| base | route | raised | verified | unverified (rejected/inconclusive) | checker accepted | strict acc. | convex cert. | MFCQ cert. |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    dists = sorted({k[-1] for k in by})
    for dist in dists:
        for route in ("bfgs", "hess", "auglag"):
            rs = [v[route] for k, v in by.items() if k[-1] == dist and route in v]
            raised = sum(r.get("raised") is not None for r in rs)
            ok = [r for r in rs if r.get("raised") is None]
            ver = sum(r["verdict"] == "verified" for r in ok)
            un = collections.Counter(r["verdict"] for r in ok if r["verdict"] != "verified")
            acc = sum(r["checker"]["accepted"] for r in ok)
            st = sum(r["checker"]["strict"] == "accepted" for r in ok)
            cv = sum(r["checker"]["convex"] == "certified" for r in ok)
            mf = sum(r["checker"]["mfcq"] == "certified" for r in ok)
            out.append(
                f"| {dist} | {route} | {raised} | {ver} | {dict(un) or '–'} | {acc} | {st} | {cv} | {mf} |"
            )
    out.append("")

    # 2. Verdict transitions bfgs -> hess.
    trans = collections.Counter()
    acc_trans = collections.Counter()
    for k, v in by.items():
        b, h = v["bfgs"], v["hess"]
        trans[(b.get("verdict") or "raised", h.get("verdict") or "raised")] += 1
        acc_trans[(b.get("checker", {}).get("accepted"), h.get("checker", {}).get("accepted"))] += 1
    out.append("## Transitions BFGS → Hessian\n")
    out.append("Library verdict: " + ", ".join(f"{a}→{b}: {c}" for (a, b), c in sorted(trans.items())))
    out.append("")
    out.append("Checker accepted: " + ", ".join(f"{a}→{b}: {c}" for (a, b), c in sorted(acc_trans.items(), key=str)))
    out.append("")

    # 3. Verified F per case against the best verified F of the three routes.
    out.append("## F against the best verified F of the three routes\n")
    out.append(f"Counted per configuration where at least one route verified. Gap = F_route − F_best on the mean-weight scale; > {F_TOL:g} is a distinct (worse) objective.\n")
    out.append("| route | verified, gap ≤ 1e-9 | 1e-9 < gap ≤ 1e-4 | gap > 1e-4 | not verified | max gap (verified) |")
    out.append("|---|---|---|---|---|---|")
    for route in ("bfgs", "hess", "auglag"):
        c = collections.Counter()
        worst = 0.0
        for v in by.values():
            fs = [r["F"] for r in v.values() if r.get("verdict") == "verified"]
            if not fs:
                continue
            best = min(fs)
            r = v[route]
            if r.get("verdict") != "verified":
                c["nv"] += 1
                continue
            gap = r["F"] - best
            worst = max(worst, gap)
            c["fine" if gap <= F_FINE else "mid" if gap <= F_TOL else "far"] += 1
        out.append(f"| {route} | {c['fine']} | {c['mid']} | {c['far']} | {c['nv']} | {worst:.2e} |")
    out.append("")
    out.append("Hessian − BFGS per configuration where both verified: ")
    diffs = [
        v["hess"]["F"] - v["bfgs"]["F"]
        for v in by.values()
        if v["hess"].get("verdict") == "verified" and v["bfgs"].get("verdict") == "verified"
    ]
    if diffs:
        out.append(
            f"n = {len(diffs)}, min {min(diffs):.2e}, max {max(diffs):.2e}, "
            f"hess lower by > 1e-9 in {sum(d < -F_FINE for d in diffs)}, "
            f"higher by > 1e-9 in {sum(d > F_FINE for d in diffs)}."
        )
    out.append("")

    # 3b. Laplace: no route verifies; compare F directly.
    lap = [v for k, v in by.items() if k[-1] == "laplace"]
    if lap:
        out.append("## Laplace (no route verifies): F relative to the lowest F of the three routes\n")
        out.append("| route | lowest (≤ 1e-9) | gap ≤ 1e-6 | gap > 1e-6 | median gap | max gap | median time (s) |")
        out.append("|---|---|---|---|---|---|---|")
        for route in ("bfgs", "hess", "auglag"):
            gaps, ts = [], []
            for v in lap:
                fs = [r["F"] for r in v.values() if r.get("raised") is None]
                if v[route].get("raised") is None:
                    gaps.append(v[route]["F"] - min(fs))
                ts.append(v[route]["time_s"])
            out.append(
                f"| {route} | {sum(g <= F_FINE for g in gaps)} | {sum(F_FINE < g <= 1e-6 for g in gaps)} | "
                f"{sum(g > 1e-6 for g in gaps)} | {statistics.median(gaps):.2e} | {max(gaps):.2e} | {statistics.median(ts):.2f} |"
            )
        out.append("")

    # 4. trust-constr attempt statuses, raises, restarts.
    out.append("## trust-constr attempts\n")
    out.append("| route | attempts | exact Hessian | BFGS (start NLL undefined) | status 0 (maxiter) | 1 (gtol) | 2 (xtol) | 4 | raised | fits with restarts | mean restarts |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for route in ("bfgs", "hess"):
        ev = [e for v in by.values() for e in v[route]["events"] if e["event"] == "trust-constr"]
        st = collections.Counter(e.get("status") for e in ev)
        fits = [v[route] for v in by.values() if v[route].get("raised") is None]
        out.append(
            f"| {route} | {len(ev)} | {sum(e['hess'] for e in ev)} | "
            f"{sum(e.get('start_defined') is False for e in ev)} | {st[0]} | {st[1]} | {st[2]} | {st[4]} | "
            f"{sum('raised' in e for e in ev)} | {sum(r['n_restarts'] > 0 for r in fits)} | "
            f"{statistics.mean(r['n_restarts'] for r in fits):.2f} |"
        )
    out.append("")
    out.append("Same, smooth bases only (Laplace excluded):\n")
    out.append("| route | attempts | status 0 | 1 | 2 | 4 | fits with restarts |")
    out.append("|---|---|---|---|---|---|---|")
    for route in ("bfgs", "hess"):
        vs = [v for k, v in by.items() if k[-1] != "laplace"]
        ev = [e for v in vs for e in v[route]["events"] if e["event"] == "trust-constr"]
        st = collections.Counter(e.get("status") for e in ev)
        out.append(
            f"| {route} | {len(ev)} | {st[0]} | {st[1]} | {st[2]} | {st[4]} | "
            f"{sum(v[route].get('n_restarts', 0) > 0 for v in vs)} |"
        )
    out.append("")

    # 5. SLSQP refinement.
    out.append("## SLSQP refinement (≤ 1000 rows)\n")
    out.append("Refinement calls include rows > 1000, where it returns at once. \"Accepted\" means the refinement's point replaced trust-constr's; \"moved\" that it differs by > 1e-12.\n")
    out.append("| route | bases | calls | accepted | moved | max |Δθ| | ΔNLL range (moved) | moved by > 1e-6 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for route in ("bfgs", "hess"):
        for label, pred in (("smooth", lambda d: d != "laplace"), ("laplace", lambda d: d == "laplace")):
            ev = [
                e
                for k, v in by.items()
                if pred(k[-1])
                for e in v[route]["events"]
                if e["event"] == "slsqp_refinement"
            ]
            ch = [e for e in ev if e["changed"]]
            mv = [e for e in ch if e["dtheta"] > 1e-12]
            dn = [e["dnll"] for e in mv if isinstance(e.get("dnll"), float)]
            out.append(
                f"| {route} | {label} | {len(ev)} | {len(ch)} | {len(mv)} | "
                f"{max((e['dtheta'] for e in ch), default=0):.2e} | "
                f"{(f'{min(dn):.2e} … {max(dn):.2e}' if dn else '–')} | "
                f"{sum(e['dtheta'] > 1e-6 for e in mv)} |"
            )
    out.append("")

    # 6. Barrier bias above 1000 rows: polish from the returned point.
    out.append("## Fits above 1000 rows (no SLSQP refinement): ADR 0008 polish from the returned θ\n")
    out.append("A converged polish that lowers F means the returned point was off its active set (barrier- or stop-biased).\n")
    out.append("| route | fits (smooth bases) | polish converged | ΔF > 1e-12 | max ΔF | max |Δθ| |")
    out.append("|---|---|---|---|---|---|")
    for route in ("bfgs", "hess"):
        rs = [
            v[route]
            for k, v in by.items()
            if k[2] > 1000 and k[-1] != "laplace" and v[route].get("raised") is None
        ]
        conv = [r for r in rs if r.get("polish_converged")]
        out.append(
            f"| {route} | {len(rs)} | {len(conv)} | {sum(r['polish_dF'] > 1e-12 for r in conv)} | "
            f"{max((r['polish_dF'] for r in conv), default=0):.2e} | "
            f"{max((r['polish_dtheta'] for r in conv), default=0):.2e} |"
        )
    out.append("")
    out.append("Minimum monotonicity slack of the returned point, fits above 1000 rows (smooth bases):\n")
    for route in ("bfgs", "hess", "auglag"):
        sl = [
            v[route]["checker"]["min_slack"]
            for k, v in by.items()
            if k[2] > 1000 and k[-1] != "laplace" and v[route].get("raised") is None
        ]
        out.append(f"- {route}: min {min(sl):.2e}, median {statistics.median(sl):.2e}")
    out.append("")

    # 7. Time.
    out.append("## Fit time (s, one timed fit per configuration, warm process)\n")
    out.append("| cell (oy×ox, n) | bases | BFGS median | Hessian median | auglag median | median ratio BFGS/Hessian |")
    out.append("|---|---|---|---|---|---|")
    cells = sorted({k[:3] for k in by})
    for cell in cells:
        for label, pred in (("smooth", lambda d: d != "laplace"), ("laplace", lambda d: d == "laplace")):
            vs = [v for k, v in by.items() if k[:3] == cell and pred(k[-1])]
            if not vs:
                continue
            tb = [v["bfgs"]["time_s"] for v in vs]
            th = [v["hess"]["time_s"] for v in vs]
            ta = [v["auglag"]["time_s"] for v in vs]
            ratio = statistics.median(b / h for b, h in zip(tb, th))
            out.append(
                f"| {cell[0]}×{cell[1]}, {cell[2]} | {label} | {statistics.median(tb):.3f} | "
                f"{statistics.median(th):.3f} | {statistics.median(ta):.3f} | {ratio:.2f} |"
            )
    out.append("")

    # 8. Every configuration where the routes disagree on verdict or acceptance.
    out.append("## Configurations where BFGS and Hessian differ in verdict, acceptance or F > 1e-6\n")
    lines = []
    for k, v in sorted(by.items(), key=str):
        b, h = v["bfgs"], v["hess"]
        if (
            b.get("verdict") != h.get("verdict")
            or b.get("checker", {}).get("accepted") != h.get("checker", {}).get("accepted")
            or (b.get("F") is not None and h.get("F") is not None and abs(b["F"] - h["F"]) > 1e-6)
        ):
            lines.append(
                f"- {k}: bfgs {b.get('verdict') or b.get('raised')} acc={b.get('checker', {}).get('accepted')} "
                f"F={b.get('F')}; hess {h.get('verdict') or h.get('raised')} "
                f"acc={h.get('checker', {}).get('accepted')} F={h.get('F')}; auglag F={v['auglag'].get('F')} "
                f"{v['auglag'].get('verdict')}"
            )
    out.extend(lines or ["None."])
    print("\n".join(out))


if __name__ == "__main__":
    main()
