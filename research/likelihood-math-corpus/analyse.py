# ruff: noqa: E501 -- evidence script; table rows are long by design.
"""Summarise results.json + r_results.json into matrix.md (#183)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
GATES = ("F_ok", "row_ok", "grad_ok", "hess_ok")


def fl(x: Any) -> float:
    if x is None:
        return float("nan")
    if isinstance(x, str):
        return float(x.replace("Infinity", "inf").replace("Inf", "inf"))
    return float(x)


def arr(v: Any) -> np.ndarray:
    if isinstance(v, list) and v and isinstance(v[0], list):
        return np.array([[fl(z) for z in r] for r in v])
    return np.array([fl(z) for z in v])


def g(x: float) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.1e}"


def passes(r: dict, k: str) -> bool | None:
    return r.get(k) if k in r else None


def tally(rows: list[dict], key: str) -> str:
    vals = [passes(r, key) for r in rows]
    ok = sum(v is True for v in vals)
    bad = sum(v is False for v in vals)
    na = sum(v is None for v in vals)
    return f"{ok}/{ok + bad}" + (f" (+{na} n/a)" if na else "")


def mx(rows: list[dict], key: str) -> float:
    v = [fl(r[key]) for r in rows if key in r and r[key] is not None]
    return max(v) if v else float("nan")


def main() -> None:
    res = json.loads((HERE / "results.json").read_text())
    rr = json.loads((HERE / "r_results.json").read_text())
    L: list[str] = ["# #183 mandatory-corpus extension: generated tables", ""]
    pv = res["provenance"]
    L += [f"Library sha256 `{pv['library_source_sha256']}`, checkout `{pv['checkout']}`, "
          f"Python {pv['python']}, NumPy {pv['numpy']}, SciPy {pv['scipy']}, {pv['platform']}. "
          f"R: {rr['r_version']}, mlt {rr['mlt']}, tram {rr['tram']}, basefun {rr['basefun']}, "
          f"variables {rr['variables']}.", ""]
    L += ["Gates (per unit weight): " + ", ".join(f"{k}={v}" for k, v in res["gates"].items()), ""]
    L += ["## Calibration", "", "```", json.dumps(res["calibration"], indent=1), "```", ""]

    # ------------------------------------------------------------------ interaction
    it = res.get("interaction", [])
    L += ["## Interaction × scale × x-basis (exact data)", "",
          f"{len(it)} records. Hessian oracle: cs+Richardson (Laplace: branch formula). "
          "`TT`, `Tg`, `gg` = max Hessian gate ratio in the Θ-Θ, Θ-γ and γ-γ blocks "
          "(ratio > 1 fails). SE = max relative error of sqrt(diag H⁻¹) where both are PD.", "",
          "| link | x-basis | q_s | n | F | row | grad | score Σ err | Hess | TT max | Tg max | gg max | SE max | kink-near |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    grp: dict[tuple, list] = defaultdict(list)
    for r in it:
        grp[(r["link"], r["xbasis"], r["n_scale"])].append(r)
    for (link, xb, ns), rows in grp.items():
        def bm(b: str, rows: list = rows) -> float:
            v = [r["hess_blocks"][b]["ratio"] for r in rows if "hess_blocks" in r and b in r["hess_blocks"]]
            return max(v) if v else float("nan")
        se = [r["se"]["max_rel_se_err"] for r in rows if r.get("se")]
        L.append(f"| {link} | {xb} | {ns} | {len(rows)} | {tally(rows, 'F_ok')} | {tally(rows, 'row_ok')} | "
                 f"{tally(rows, 'grad_ok')} | {g(mx(rows, 'score_sum_err'))} | {tally(rows, 'hess_ok')} | "
                 f"{g(bm('TT'))} | {g(bm('Tg'))} | {g(bm('gg'))} | {g(max(se) if se else float('nan'))} | "
                 f"{sum(r.get('kink_near', False) for r in rows)} |")
    L += ["", "### Interaction Hessian by weight multiplier and point (seed 0)", "",
          "| mult | point | n | Hess pass | max ratio | max abs err | median ratio |", "|---|---|---|---|---|---|---|"]
    for mult in (1.0, 1e4, 1e8):
        for pt in ("start", "perturbed", "tail"):
            rows = [r for r in it if r["seed"] == 0 and r["mult"] == mult and r["point"] == pt
                    and not r.get("kink_near")]
            rat = [r["hess_ratio"] for r in rows if "hess_ratio" in r]
            L.append(f"| {mult:g} | {pt} | {len(rows)} | {tally(rows, 'hess_ok')} | {g(max(rat))} | "
                     f"{g(mx(rows, 'hess_err'))} | {g(float(np.median(rat)))} |")
    nonhess = [r for r in it if any(r.get(k) is False for k in ("F_ok", "row_ok", "grad_ok"))
               or "lib_error" in r or "hess_error" in r or "score_error" in r
               or (r.get("score_sum_err") or 0) > 1e-12]
    L += ["", f"Interaction records failing a value/row/gradient/score gate or raising: {len(nonhess)}", ""]
    for r in nonhess[:20]:
        L.append(f"- {r['link']} {r['xbasis']} q_s={r['n_scale']} {r['offset']} {r['weights']} "
                 f"×{r['mult']:g} seed {r['seed']} {r['point']}: F {g(r.get('F_err'))} row {g(r.get('row_wmean_err'))} "
                 f"grad ratio {g(r.get('grad_ratio'))} {r.get('lib_error', '')}{r.get('hess_error', '')}")
    by_seed = defaultdict(list)
    for r in it:
        if r["mult"] == 1.0:
            by_seed[r["seed"]].append(r)
    L += ["", "### Interaction data sensitivity (multiplier 1)", "",
          "| seed | n | F | row | grad | Hess | max grad ratio | max Hess ratio (non-kink) |", "|---|---|---|---|---|---|---|---|"]
    for s, rows in sorted(by_seed.items()):
        nk = [r for r in rows if not r.get("kink_near")]
        L.append(f"| {s} | {len(rows)} | {tally(rows, 'F_ok')} | {tally(rows, 'row_ok')} | {tally(rows, 'grad_ok')} | "
                 f"{tally(rows, 'hess_ok')} | {g(mx(rows, 'grad_ratio'))} | {g(mx(nk, 'hess_ratio'))} |")

    fit = res.get("inter_fitted", [])
    L += ["", "### Interaction FD Hessian at R's MLE (existing R fixtures)", "",
          "| fixture | link | n | θ | oracle ‖∇F‖∞ | Hess | max ratio | TT | Tg | gg | max rel SE err | cond(H) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in fit:
        hb = r["hess_blocks"]
        L.append(f"| {r['name']} | {r['link']} | {r['n']} | {r['n_theta']} | {g(r['oracle_grad_inf'])} | "
                 f"{'pass' if r['hess_ok'] else 'fail'} | {r['hess_ratio']:.2f} | {hb['TT']['ratio']:.2f} | "
                 f"{f"{hb['Tg']['ratio']:.2f}" if "Tg" in hb else "—"} | {f"{hb['gg']['ratio']:.3f}" if "gg" in hb else "—"} | "
                 f"{g(r['se']['max_rel_se_err'])} | {r['se']['cond_H']:.0f} |")

    # ------------------------------------------------------------------ seeds
    sd = res.get("seeds", [])
    L += ["", "## Shift-path case matrix at dataset seeds 0, 1, 2", "",
          f"{len(sd)} records: the #173 configurations (link × censoring × rotated design/offset/weights × point), "
          "each at seeds 0, 1, 2. A failure is attributed to F1 when an interval/truncation window has a lower "
          "end at or above the link's narrow-branch threshold, to L2 when a Laplace evaluation is within 1e-2 of "
          "the kink; anything else is listed as unexplained.", "",
          "| seed | n | F | row | grad | Hess | errors |", "|---|---|---|---|---|---|---|"]
    for s in (0, 1, 2):
        rows = [r for r in sd if r["seed"] == s]
        L.append(f"| {s} | {len(rows)} | {tally(rows, 'F_ok')} | {tally(rows, 'row_ok')} | {tally(rows, 'grad_ok')} | "
                 f"{tally(rows, 'hess_ok')} | {sum('lib_error' in r for r in rows)} |")
    fails = [r for r in sd if any(r.get(k) is False for k in GATES) or "lib_error" in r]
    attrib: dict[str, list] = defaultdict(list)
    for r in fails:
        if r.get("f1_exposed"):
            attrib["F1 (upper-tail interval/window)"].append(r)
        elif r["link"] == "laplace" and (r.get("kink_near") or r.get("min_abs_h", 1.0) < 5e-2):
            # #173 flags |h| < 1e-2; the coarse Richardson^2 oracle (outer step
            # 1e-2) reaches further, see laplace_recheck.
            attrib["L2 (Laplace kink within oracle reach, inconclusive)"].append(r)
        else:
            attrib["unexplained"].append(r)
    L += ["", "| attribution | records | seeds | links × censoring | failing gates |", "|---|---|---|---|---|"]
    for k, rows in attrib.items():
        lc = sorted({f"{r['link']}/{r['cens']}" for r in rows})
        gates = sorted({gk for r in rows for gk in GATES if r.get(gk) is False})
        L.append(f"| {k} | {len(rows)} | {sorted({r['seed'] for r in rows})} | {', '.join(lc)} | {', '.join(gates)} |")
    for r in attrib.get("unexplained", [])[:30]:
        L.append(f"- unexplained: {r['link']} {r['cens']} {r['design']} {r['offset']} {r['weights']} cfg {r['config']} "
                 f"seed {r['seed']} {r['point']}: F {g(r.get('F_err'))} row {g(r.get('row_wmean_err'))} "
                 f"grad {g(r.get('grad_ratio'))} hess {g(r.get('hess_ratio'))} maxlo {r.get('max_lower_h')} {r.get('lib_error', '')}")
    lr = res.get("laplace_recheck")
    if lr:
        L += ["", f"Laplace recheck (the seed-2 record with min |h| = {lr['min_abs_h']:.4f}): "
              + "; ".join(f"oracle {k.replace('_', ' ')}: ratio {v['ratio']:.2g} ({'pass' if v['ok'] else 'fail'})"
                          for k, v in lr.items() if k.startswith("outer"))]
    # verdict stability across seeds
    key = lambda r: (r["link"], r["cens"], r["config"], r["point"])  # noqa: E731
    by_cfg: dict[tuple, dict] = defaultdict(dict)
    for r in sd:
        by_cfg[key(r)][r["seed"]] = tuple(r.get(k) for k in GATES)
    unstable = {k: v for k, v in by_cfg.items() if len(set(v.values())) > 1}
    L += ["", f"Configurations whose gate verdicts change with the dataset seed: {len(unstable)} of {len(by_cfg)}.", ""]
    for k, v in sorted(unstable.items()):
        L.append(f"- {k}: " + "; ".join(f"seed {s}: " + "".join("✓" if x else ("✗" if x is False else "·") for x in vv)
                                        for s, vv in sorted(v.items())))
    L += ["", "| seed | max F err (passing-domain) | max grad ratio | max Hess ratio (analytic, non-kink) |", "|---|---|---|---|"]
    for s in (0, 1, 2):
        rows = [r for r in sd if r["seed"] == s and not r.get("f1_exposed") and not r.get("kink_near")]
        an = [r for r in rows if r["link"] not in ("laplace", "exponential")]
        L.append(f"| {s} | {g(mx(rows, 'F_err'))} | {g(mx(rows, 'grad_ratio'))} | {g(mx(an, 'hess_ratio'))} |")

    # ------------------------------------------------------------------ polr
    po = res["polr"]
    L += ["", "## Polr / ordinal likelihood (OrdinalBasis, INTERVAL)", "",
          f"{len(po)} records. `f1` = records with a two-sided row whose lower end is at or above the threshold.", "",
          "| link | point | n | encoding | f1 | F | row | grad | Hess | max F err | max grad ratio | errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for link in ("logistic", "normal", "min_extreme_value"):
        for pt in ("true", "perturbed", "lower_tail", "upper_tail", "beyond_clip"):
            rows = [r for r in po if r["link"] == link and r["point"] == pt]
            L.append(f"| {link} | {pt} | {len(rows)} | {sum(r['encoding_ok'] for r in rows)} | "
                     f"{sum(r['f1_exposed'] for r in rows)} | {tally(rows, 'F_ok')} | {tally(rows, 'row_ok')} | "
                     f"{tally(rows, 'grad_ok')} | {tally(rows, 'hess_ok')} | {g(mx(rows, 'F_err'))} | "
                     f"{g(mx(rows, 'grad_ratio'))} | {sum('lib_error' in r for r in rows)} |")
    f1r = [r for r in po if r["f1_exposed"] and "lib_F" in r]
    hi = sum(r["lib_F"] > r["oracle_F"] for r in f1r)
    L += ["", f"Direction of the F1 value error on Polr upper-tail records: library F > oracle F "
          f"(likelihood understated) in {hi} of {len(f1r)}."]
    unexp = [r for r in po if (any(r.get(k) is False for k in GATES) or "lib_error" in r)
             and not r["f1_exposed"] and r["point"] != "beyond_clip"]
    L += ["", f"Polr failures without F1 exposure (excluding beyond-clip points): {len(unexp)}", ""]
    errs = sorted({r["lib_error"][:60] for r in po if "lib_error" in r})
    L += [f"Library errors: {errs}", ""]

    # ------------------------------------------------------------------ R parity
    L += ["## Same-parameter R parity", "",
          "Interaction: per unit weight; map = max |R tensor design × mapped Θ (× scale) − independent h|. "
          "R `Hessian()` for scaled models evaluates `optimHess` at the fitted coefficients, not at `parm` "
          "(mlt 1.8.4 `.mlt_setup`), so the R Hessian column is a reference only for q_s = 0.", "",
          "| case | map | F py−R | F R−oracle | grad py−R | grad R−oracle | H R−oracle | H py−oracle |",
          "|---|---|---|---|---|---|---|---|"]
    for i, r in zip(res["r_inputs"]["interaction"], rr["interaction"], strict=True):
        W = float(np.sum(arr(i["weights"])))
        perm = np.array(r["perm"]) - 1
        mp = float(np.max(np.abs(arr(r["trafo_exact"]) - arr(i["h_exact_no_offset"]))))
        rn = -fl(r["logLik"])
        gR = np.empty(len(perm))
        gR[perm] = arr(r["score_sum"])
        HR = arr(r["hessian"])
        HRp = np.empty_like(HR)
        HRp[np.ix_(perm, perm)] = HR
        go, Ho = arr(i["oracle_grad"]), arr(i["oracle_hess"])
        L.append(f"| {i['id']} | {g(mp)} | {g(abs(rn - fl(i['py_nll'])) / W)} | {g(abs(rn - i['oracle_nll']) / W)} | "
                 f"{g(np.max(np.abs(gR - arr(i['py_grad']))) / W)} | {g(np.max(np.abs(gR - go)) / W)} | "
                 f"{g(np.max(np.abs(HRp - Ho)) / W)} | {g(np.max(np.abs(arr(i['py_hess']) - Ho)) / W)} |")
    L += ["", "Polr: R parm = [cutpoints | −β]; gradient/Hessian mapped back by the same sign matrix. "
          "`maxlo` = largest lower end h over two-sided rows.", "",
          "| case | maxlo | map | F R−oracle | F py−oracle | grad R−oracle | grad py−oracle | H R−oracle | H py−oracle |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, r in zip(res["r_inputs"]["polr"], rr["polr"], strict=True):
        W = float(np.sum(arr(i["weights"])))
        K = i["K"]
        M = np.diag(np.r_[np.ones(K - 1), -np.ones(2)])
        mp = float(np.max(np.abs(arr(r["trafo_row1"]) - arr(r["expected_trafo_row1"]))))
        rn = -fl(r["logLik"])
        go, Ho = arr(i["oracle_grad"]), arr(i["oracle_hess"])
        sR = arr(r["score_sum"]) if isinstance(r.get("score_sum"), list) else None
        HR = arr(r["hessian"]) if isinstance(r.get("hessian"), list) else None
        gRe = g(np.max(np.abs(M @ sR - go)) / W) if sR is not None and np.all(np.isfinite(sR)) else "non-finite"
        HRe = g(np.max(np.abs(M @ HR @ M - Ho)) / W) if HR is not None and np.all(np.isfinite(HR)) else "non-finite"
        py_ok = isinstance(i["py_nll"], (int, float))
        L.append(f"| {i['id']} | {i['max_lower_h']:.2f} | {g(mp)} | {g(abs(rn - i['oracle_nll']) / W) if np.isfinite(rn) else 'R logLik −Inf'} | "
                 f"{g(abs(fl(i['py_nll']) - i['oracle_nll']) / W) if py_ok else i['py_nll']} | {gRe} | "
                 f"{g(np.max(np.abs(arr(i['py_grad']) - go)) / W) if py_ok else '—'} | {HRe} | "
                 f"{g(np.max(np.abs(arr(i['py_hess']) - Ho)) / W) if py_ok else '—'} |")

    # ------------------------------------------------------------------ practice
    pr = res.get("polr_practice", [])
    L += ["", "## Polr fits in practice (instrumented `_log_diff_ndtr`)", "",
          "`traj` = every evaluation during the fit; `final` = the returned θ. Interval error is |library − "
          "oracle| on the (clipped) arguments the library passed, so it isolates F1. Oracle ‖∇F‖∞ is the "
          "independent gradient at the returned θ (unconstrained cutpoints are interior unless tied).", "",
          "| design | fit link | solver | K | n | traj max lower h | threshold | traj max interval err | calls > gate | final max lower h | final F1 rows | final F err | oracle ‖∇F‖∞ | F(py) − F(R) | error |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in pr:
        L.append(f"| {r['name']} | {r['link']} | {r['solver']} | {r['K']} | {r['n']} | {fl(r['traj_max_lower_h']):.2f} | "
                 f"{r['f1_threshold']} | {g(fl(r['traj_max_interval_err']))} | {r['traj_calls_over_gate']}/{r['traj_calls']} | "
                 f"{'—' if r.get('final_max_lower_h') is None else f'{r['final_max_lower_h']:.2f}'} | {r.get('final_f1_rows', '—')} | "
                 f"{g(r.get('final_F_err'))} | {g(r.get('final_oracle_grad_inf'))} | {g(r.get('F_py_minus_F_r_oracle'))} | "
                 f"{r.get('fit_error', '')} |")
    (HERE / "matrix.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
