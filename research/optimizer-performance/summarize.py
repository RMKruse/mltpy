"""Full denominators, matched-quality comparisons and inspectable evidence."""
# ruff: noqa: E501

import hashlib
import json
import time
import warnings
from collections import Counter, defaultdict

import campaign as C
import numpy as np
import quality as Q

HERE = C.HERE


def finite(value):
    return isinstance(value, (int, float)) and np.isfinite(value)


def stats(values):
    a = np.asarray([v for v in values if finite(v)])
    if not len(a):
        return None
    q1, q3 = np.quantile(a, [0.25, 0.75])
    return dict(
        n=len(a),
        median=float(np.median(a)),
        q1=float(q1),
        q3=float(q3),
        minimum=float(a.min()),
        maximum=float(a.max()),
    )


def bootstrap(values):
    a = np.asarray(values)
    medians = np.median(
        np.random.default_rng(172).choice(a, size=(2000, len(a))), axis=1
    )
    return np.quantile(medians, [0.025, 0.975]).tolist()


def fmt(values, scale=1000):
    s = stats(values)
    if s is None:
        return "—"
    return f"{s['median'] * scale:.3g} [{s['minimum'] * scale:.3g}–{s['maximum'] * scale:.3g}] ({s['n']})"


def load():
    manifest = json.loads((HERE / "manifest.json").read_text())
    extension = HERE / "extension_manifest.json"
    if extension.exists():
        manifest["jobs"] += json.loads(extension.read_text())["jobs"]
    records, missing = [], []
    for job in manifest["jobs"]:
        path = HERE / "runs" / (job["id"] + ".json")
        if not path.exists():
            rec = dict(job, outcome="not run", warmup=False)
            records.append(rec)
            missing.append(job["id"])
            continue
        payload = json.loads(path.read_text())
        for r in payload:
            assert all(
                r[k] == job[k] for k in ("id", "case", "solver", "population", "kind")
            ), (job, r)
        records.extend(payload)
    return manifest, records, missing


def compare_points(left, right, distribution):
    cdf, sf, density, grid = distribution(left)
    cdf0, sf0, density0, _ = distribution(right)
    gap = abs(left["validation"]["F_ind"] - right["validation"]["F_ind"])
    cdf_error = float(max(np.max(np.abs(cdf - cdf0)), np.max(np.abs(sf - sf0))))
    density_error, density_pass = None, True
    if density is not None:
        valid = np.isfinite(density) & np.isfinite(density0)
        density_error = float(
            np.max(np.abs(density[valid] - density0[valid]), initial=0)
        )
        density_pass = bool(
            np.all(
                (np.isfinite(density) & np.isfinite(density0)) | (density == density0)
            )
            and density_error <= 1e-6
        )
    return dict(
        pass_gate=bool(gap <= 1e-6 and cdf_error <= 1e-6 and density_pass),
        mean_NLL_gap=gap,
        cdf_survival_max=cdf_error,
        finite_logdensity_max=density_error,
        grid_points=len(grid["grid"]),
        row_indices=grid["indices"].tolist(),
    )


def pair_key(left, right):
    return f"{left['id']}/{left.get('repetition', 0)}:{right['id']}/{right.get('repetition', 0)}"


def formula_verdict(rec):
    if rec["outcome"] != "returned":
        return "unavailable"
    validation = rec.get("validation", {})
    if any(
        finite(validation.get(k)) and validation[k] > 1e-9
        for k in ("same_param_dF", "mean_absolute_row_error")
    ):
        return "rejected"
    return (
        "accepted on exercised rows"
        if finite(validation.get("mean_absolute_row_error"))
        else "inconclusive: per-row gate not reached"
    )


def evaluation_verdict(rec):
    result = rec["audit"]
    if result.get("inference_verdict"):
        return result["inference_verdict"]
    formula = formula_verdict(rec)
    if (
        formula == "rejected"
        or result.get("r_gradient_ratio", 0) > 1
        or result.get("r_jacobian_ratio", 0) > 1
    ):
        return "rejected"
    if formula.startswith("accepted") and rec.get("validation", {}).get("grad_ok"):
        return "accepted on exercised values/scores"
    return "inconclusive" if rec["outcome"] == "returned" else "unavailable"


def pair_exclusion(left, right, checks):
    for label, r in (("numerator", left), ("denominator", right)):
        if r["audit"]["verdict"] != "accepted":
            reason = r["audit"].get("reason") or next(
                iter(r.get("validation", {}).get("reasons", [])), r["outcome"]
            )
            return f"{label} {r['audit']['verdict']}: {reason}"
        if not r.get("comparison_eligible"):
            return f"{label} outside best-known mean-NLL gate"
    check = checks.get(pair_key(left, right))
    if check is None:
        return "distribution comparison unavailable"
    if check["pass_gate"]:
        return None
    if check["cdf_survival_max"] > 1e-6:
        return "CDF/survival gate"
    if finite(check["finite_logdensity_max"]) and check["finite_logdensity_max"] > 1e-6:
        return "finite log-density gate"
    return "zero/infinite or undefined probability behavior"


def main():
    started = time.perf_counter()
    manifest, records, missing = load()
    cases = {r["case"]: C.build(r["case"]) for r in records}
    cached = {}
    previous_summary = HERE / "summary.json"
    if previous_summary.exists() and (HERE / "records.json").exists():
        prior = json.loads(previous_summary.read_text())
        if (
            prior["source_sha256"]["quality.py"]
            == hashlib.sha256((HERE / "quality.py").read_bytes()).hexdigest()
        ):
            cached = {
                (r["id"], r.get("repetition", 0), r.get("warmup", False)): r
                for r in json.loads((HERE / "records.json").read_text())
            }
    reused = 0
    # Every accepted timed point gets the additional closed-form oracle check.
    # This time is retained separately, then included in time to acceptance.
    for i, rec in enumerate(records):
        C.write(
            HERE / "summarize.progress.json",
            dict(start=time.monotonic(), phase="validation", record=i),
        )
        start = time.perf_counter()
        previous = cached.get(
            (rec["id"], rec.get("repetition", 0), rec.get("warmup", False))
        )
        if previous and all(previous.get(k) == v for k, v in rec.items()):
            rec["audit"] = previous["audit"]
            rec["additional_validation_s"] = previous["additional_validation_s"]
            reused += 1
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rec["audit"] = Q.point_check(cases[rec["case"]], rec)
            except Exception as exc:
                rec["audit"] = dict(
                    verdict="inconclusive",
                    solution_verdict="inconclusive",
                    reason=f"supplemental checker: {exc!r}",
                )
            rec["additional_validation_s"] = time.perf_counter() - start
        rec["accepted_s"] = (
            rec["fit_s"]
            + rec["validation_s"]
            + rec["additional_validation_s"]
            + rec.get("r_checks_s", 0)
            + rec.get("initial_validation_s", 0)
            if rec["audit"]["verdict"] == "accepted"
            and finite(rec.get("fit_s"))
            and finite(rec.get("validation_s"))
            else None
        )
        rec["five_verdicts"] = dict(
            model_correctness=formula_verdict(rec),
            evaluation_consistency=evaluation_verdict(rec),
            constrained_solution_validity=rec["audit"]["solution_verdict"],
            reference_parity="inconclusive: no independently accepted R comparator",
            solver_reliability=dict(
                raw_success=rec.get("raw_success"),
                n_restarts=rec.get("n_restarts"),
                outcome=rec["outcome"],
            ),
        )
        if i % 200 == 0:
            print("verified", i, "of", len(records), flush=True)
    by_case = defaultdict(list)
    for r in records:
        by_case[r["case"]].append(r)
    # Compare at the best independently valid point found in this fixed
    # campaign. This is a best-known comparator, not a global certificate.
    quality_pairs, pair_checks = [], {}
    for name, rows in by_case.items():
        C.write(
            HERE / "summarize.progress.json",
            dict(start=time.monotonic(), phase="validation", case=name),
        )
        accepted = [
            r
            for r in rows
            if r["audit"]["solution_verdict"] == "accepted"
            and finite(r.get("validation", {}).get("F_ind"))
        ]
        if not accepted:
            continue
        best = min(accepted, key=lambda r: r["validation"]["F_ind"])
        for r in rows:
            r["comparison_eligible"] = bool(
                r["audit"]["verdict"] == "accepted"
                and abs(
                    r.get("validation", {}).get("F_ind", np.inf)
                    - best["validation"]["F_ind"]
                )
                <= 1e-6
            )
        cache = {}

        def distribution(rec):
            key = tuple(rec["theta"])
            if key not in cache:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cache[key] = Q.distributions(cases[name], np.asarray(rec["theta"]))
            return cache[key]

        try:
            distribution(best)
        except Exception as exc:
            for r in rows:
                r["quality_match"] = dict(
                    pass_gate=False, reason=f"distribution oracle: {exc!r}"
                )
            continue
        for r in rows:
            if r["audit"]["verdict"] != "accepted":
                r["quality_match"] = dict(
                    pass_gate=False, reason="independent acceptance failed"
                )
                continue
            r["quality_match"] = dict(
                compare_points(r, best, distribution), best_job=best["id"]
            )
        references = [
            r
            for r in accepted
            if r["solver"] == "R"
            and (
                r["population"] == "r_prepared"
                or cases[name]["base_distribution"] != "exponential"
            )
        ]
        if references:
            reference = min(references, key=lambda r: r["validation"]["F_ind"])
            for r in accepted:
                check = compare_points(r, reference, distribution)
                r["five_verdicts"]["reference_parity"] = dict(
                    verdict="accepted" if check["pass_gate"] else "rejected",
                    reference_job=reference["id"],
                    **check,
                )
        warm_case = {
            (r["population"], r["solver"], r["repetition"]): r
            for r in rows
            if r["kind"] == "warm" and not r.get("warmup")
        }
        for rep in range(10):
            requested = [
                ((pop, "auglag", rep), (pop, other, rep))
                for pop in C.POPULATIONS
                for other in ("slsqp", "trust-constr")
            ]
            requested += [
                ((rpop, "R", rep), (pypop, solver, rep))
                for pypop, rpop in (("prepared", "r_prepared"), ("public", "r_public"))
                for solver in C.SOLVERS
            ]
            for left_key, right_key in requested:
                left, right = warm_case.get(left_key), warm_case.get(right_key)
                if (
                    left
                    and right
                    and left.get("comparison_eligible")
                    and right.get("comparison_eligible")
                ):
                    pair_checks[pair_key(left, right)] = compare_points(
                        left, right, distribution
                    )
        quality_pairs.append(
            dict(
                case=name,
                best_job=best["id"],
                best_F=best["validation"]["F_ind"],
                accepted_points=len(accepted),
                matched_points=sum(
                    r.get("quality_match", {}).get("pass_gate", False) for r in rows
                ),
            )
        )
    cold = [r for r in records if r["kind"] == "cold" and r.get("repetition", 0) == 0]
    warm = [r for r in records if r["kind"] == "warm" and not r.get("warmup")]
    matrix = [
        "# First coverage pass",
        "",
        "All observations retained. Each cell is observed fit ms / final validity / raw status. A=accepted, R=rejected, I=inconclusive; raw ✓/✗ is separate. Public validity includes its eager observed-information gate. No repeated-fit observations appear here.",
        "",
        "| Case | Population | auglag | SLSQP | trust-constr |",
        "|---|---|---|---|---|",
    ]
    for row in manifest["cases"]:
        for pop in C.POPULATIONS:
            cells = []
            for solver in C.SOLVERS:
                matches = [
                    r
                    for r in cold
                    if r["case"] == row["name"]
                    and r["population"] == pop
                    and r["solver"] == solver
                ]
                if not matches:
                    cells.append("not run")
                    continue
                r = matches[0]
                if r["outcome"] != "returned":
                    cells.append(r["outcome"])
                    continue
                cells.append(
                    f"{r['fit_s'] * 1000:.3g} / {r['audit']['verdict'][0].upper()} / {'✓' if r['raw_success'] else '✗'}"
                )
            matrix.append(f"| {row['name']} | {pop} | {' | '.join(cells)} |")
    (HERE / "matrix.md").write_text("\n".join(matrix) + "\n")
    reliability = []
    for pop in (*C.POPULATIONS, "r_prepared", "r_public"):
        for solver in (*C.SOLVERS, "R"):
            rows = [
                r
                for r in cold
                if r["population"] == pop
                and r["solver"] == solver
                and not r["case"].startswith("contract_")
            ]
            if rows:
                reliability.append(
                    dict(
                        population=pop,
                        solver=solver,
                        denominator=len(rows),
                        outcomes=dict(Counter(r["outcome"] for r in rows)),
                        audit=dict(Counter(r["audit"]["verdict"] for r in rows)),
                        raw_success=sum(r.get("raw_success", False) for r in rows),
                        raw_false_success=sum(
                            r.get("raw_success", False)
                            and r["audit"]["solution_verdict"] == "rejected"
                            for r in rows
                        ),
                        raw_unverified_success=sum(
                            r.get("raw_success", False)
                            and r["audit"]["solution_verdict"] == "inconclusive"
                            for r in rows
                        ),
                        restarts=sum(r.get("n_restarts", 0) for r in rows),
                        fit_s=stats([r.get("fit_s") for r in rows]),
                        time_to_accepted_s=stats([r.get("accepted_s") for r in rows]),
                    )
                )
    warm_groups = defaultdict(list)
    for r in warm:
        warm_groups[(r["case"], r["population"], r["solver"])].append(r)
    warm_stats = []
    for key, rows in sorted(warm_groups.items()):
        values = [r["accepted_s"] for r in rows if r["audit"]["verdict"] == "accepted"]
        warm_stats.append(
            dict(
                case=key[0],
                population=key[1],
                solver=key[2],
                n=len(rows),
                accepted=len(values),
                matched=sum(
                    r.get("quality_match", {}).get("pass_gate", False) for r in rows
                ),
                fit_s=stats([r.get("fit_s") for r in rows]),
                accepted_s=stats(values),
                validation_s=stats(
                    [
                        r.get("validation_s", 0)
                        + r["additional_validation_s"]
                        + r.get("r_checks_s", 0)
                        + r.get("initial_validation_s", 0)
                        for r in rows
                    ]
                ),
                median_95=bootstrap(values) if len(values) == 10 else None,
            )
        )
    # Ratios have an explicit reason even when no pair is admissible.
    ratios = []
    for name in sorted(C.REPEATED):
        for pop in C.POPULATIONS:
            for other in ("slsqp", "trust-constr"):
                left = {
                    r.get("repetition"): r
                    for r in warm_groups.get((name, pop, "auglag"), [])
                }
                right = {
                    r.get("repetition"): r
                    for r in warm_groups.get((name, pop, other), [])
                }
                pairs = [
                    (left[i], right[i]) for i in sorted(left.keys() & right.keys())
                ]
                valid = [
                    (left_item, right_item)
                    for left_item, right_item in pairs
                    if pair_exclusion(left_item, right_item, pair_checks) is None
                ]
                exclusions = Counter(
                    reason
                    for a, b in pairs
                    if (reason := pair_exclusion(a, b, pair_checks)) is not None
                )
                if len(pairs) < 10:
                    exclusions["missing repetition"] = 10 - len(pairs)
                numbers = [
                    left_item["accepted_s"] / right_item["accepted_s"]
                    for left_item, right_item in valid
                ]
                ratios.append(
                    dict(
                        case=name,
                        population=pop,
                        numerator="auglag",
                        denominator=other,
                        pairs=len(pairs),
                        accepted_matched_pairs=len(numbers),
                        ratio=stats(numbers),
                        fit_ratio=stats(
                            [left["fit_s"] / right["fit_s"] for left, right in valid]
                        ),
                        median_95=bootstrap(numbers) if len(numbers) == 10 else None,
                        excluded_counts=dict(exclusions),
                        exclusion="none"
                        if len(numbers) == 10
                        else "failed/inconclusive acceptance, quality mismatch, or absent repetition",
                    )
                )
        if name in C.R_REPEATED:
            for py_pop, r_pop in (("prepared", "r_prepared"), ("public", "r_public")):
                for solver in C.SOLVERS:
                    reference_rows = {
                        r.get("repetition"): r
                        for r in warm_groups.get((name, r_pop, "R"), [])
                    }
                    python_rows = {
                        r.get("repetition"): r
                        for r in warm_groups.get((name, py_pop, solver), [])
                    }
                    valid = [
                        (reference_rows[i], python_rows[i])
                        for i in sorted(reference_rows.keys() & python_rows.keys())
                        if pair_exclusion(
                            reference_rows[i], python_rows[i], pair_checks
                        )
                        is None
                    ]
                    exclusions = Counter(
                        reason
                        for i in sorted(reference_rows.keys() & python_rows.keys())
                        if (
                            reason := pair_exclusion(
                                reference_rows[i], python_rows[i], pair_checks
                            )
                        )
                        is not None
                    )
                    if len(reference_rows.keys() & python_rows.keys()) < 10:
                        exclusions["missing repetition"] = 10 - len(
                            reference_rows.keys() & python_rows.keys()
                        )
                    numbers = [a["accepted_s"] / b["accepted_s"] for a, b in valid]
                    ratios.append(
                        dict(
                            case=name,
                            population=py_pop,
                            numerator="R " + r_pop,
                            denominator=solver,
                            pairs=len(reference_rows.keys() & python_rows.keys()),
                            accepted_matched_pairs=len(numbers),
                            ratio=stats(numbers),
                            fit_ratio=stats(
                                [a["fit_s"] / b["fit_s"] for a, b in valid]
                            ),
                            median_95=bootstrap(numbers)
                            if len(numbers) == 10
                            else None,
                            excluded_counts=dict(exclusions),
                            exclusion="none"
                            if len(numbers) == 10
                            else "reference invalid/different feasible set, Python rejection, distribution mismatch, or missing run",
                        )
                    )
    memory = []
    for r in records:
        if r["kind"] != "memory":
            continue
        path = HERE / "runs" / (r["id"] + ".monitor.json")
        monitor = json.loads(path.read_text()) if path.exists() else {}
        memory.append(
            dict(
                case=r["case"],
                solver=r["solver"],
                population=r["population"],
                post_import_rss=r.get("post_import_rss"),
                os_peak_rss_bytes=r.get("os_peak_rss_bytes"),
                monitor=monitor,
            )
        )
    cold_groups = defaultdict(list)
    for r in records:
        if r["kind"] == "cold":
            cold_groups[(r["case"], r["population"], r["solver"])].append(r)
    cold_stats = []
    for key, rows in sorted(cold_groups.items()):
        cold_stats.append(
            dict(
                case=key[0],
                population=key[1],
                solver=key[2],
                n=len(rows),
                fit_s=stats([r.get("fit_s") for r in rows]),
                accepted_s=stats([r.get("accepted_s") for r in rows]),
                python_import_s=stats([r.get("import_s") for r in rows]),
            )
        )
    multistart = []
    for name, rows in by_case.items():
        for solver in C.SOLVERS:
            trials = [
                r
                for r in rows
                if r["solver"] == solver
                and r["population"] == "prepared"
                and (
                    (r["kind"] == "cold" and r.get("repetition", 0) == 0)
                    or r["kind"] == "multistart"
                )
            ]
            if len(trials) <= 1:
                continue
            trials.sort(key=lambda r: r["start_index"])
            service = 0.0
            first = None
            costs = []
            for r in trials:
                path = HERE / "runs" / (r["id"] + ".monitor.json")
                mon = json.loads(path.read_text()) if path.exists() else {}
                elapsed = mon.get("elapsed_s", 0.0) + r["additional_validation_s"]
                service += elapsed
                costs.append(
                    dict(
                        index=r["start_index"],
                        outcome=r["outcome"],
                        verdict=r["audit"]["solution_verdict"],
                        worker_service_s=elapsed,
                        fit_s=r.get("fit_s"),
                        validation_s=r.get("validation_s"),
                        F=r.get("validation", {}).get("F_ind"),
                    )
                )
                if first is None and r["audit"]["solution_verdict"] == "accepted":
                    first = service
            accepted_values = [
                r["validation"]["F_ind"]
                for r in trials
                if r["audit"]["solution_verdict"] == "accepted"
            ]
            multistart.append(
                dict(
                    case=name,
                    solver=solver,
                    trials=costs,
                    total_worker_service_s=service,
                    first_accepted_service_s=first,
                    best_accepted_F=min(accepted_values) if accepted_values else None,
                    meaning="ordered isolated process service, includes startup, sampled shutdown and checks; no finite value if none accepted",
                )
            )
    monitors = {
        p.name.removesuffix(".monitor.json"): json.loads(p.read_text())
        for p in (HERE / "runs").glob("[0-9]*.monitor.json")
    }
    for key, mon in monitors.items():
        progress = HERE / "runs" / (key + ".progress.json")
        if progress.exists():
            mon["last_phase"] = json.loads(progress.read_text())
        if mon["outcome"] != "completed":
            log = HERE / "runs" / mon.get("log_file", key + ".log")
            mon["worker_log"] = log.read_text() if log.exists() else ""
    C.write(HERE / "monitors.json", monitors)
    summary = dict(
        cases=len(manifest["cases"]),
        jobs=len(manifest["jobs"]),
        records=len(records),
        missing=missing,
        reliability=reliability,
        cold=cold_stats,
        warm=warm_stats,
        ratios=ratios,
        memory=memory,
        quality_comparators=quality_pairs,
        pair_quality_checks=pair_checks,
        multistart=multistart,
        additional_verification_s=time.perf_counter() - started,
        reused_point_validations=reused,
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                HERE / "campaign.py",
                HERE / "quality.py",
                HERE / "summarize.py",
                HERE / "reference.R",
                HERE / "replay_r.py",
            )
        },
    )
    C.write(HERE / "summary.json", summary)
    C.write(HERE / "records.json", records)
    details = [
        "# Warm timing distributions",
        "",
        "Milliseconds; median [min–max] (count). Repeated fits measure timing variability, not independent dataset reliability. All fits, accepted fit+validation, and independent validation are separate columns. Full IQRs and bootstrap intervals are in summary.json.",
        "",
        "| Case | Population | Solver | Accepted / measured | Matched | All fit ms | Accepted + validation ms | Validation ms |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for x in warm_stats:
        rows = warm_groups[(x["case"], x["population"], x["solver"])]
        details.append(
            f"| {x['case']} | {x['population']} | {x['solver']} | {x['accepted']}/{x['n']} | {x['matched']} | {fmt([r.get('fit_s') for r in rows])} | {fmt([r.get('accepted_s') for r in rows])} | {fmt([r.get('validation_s', 0) + r['additional_validation_s'] for r in rows])} |"
        )
    (HERE / "timings.md").write_text("\n".join(details) + "\n")
    comparisons = [
        "# Direct matched-quality comparisons",
        "",
        "Ratios are numerator / denominator; below 1 means the numerator used less time. Both points must pass acceptance, the best-known mean-NLL gate and direct pairwise CDF/survival/log-density gates. Matching the best point's entire distribution is a separate diagnostic in timings.md. Intervals are descriptive paired-bootstrap 95% intervals for fit plus independent validation, only for ten admitted repetitions.",
        "",
        "| Case | Population | Numerator / denominator | Admitted / 10 | Median fit ratio | Median fit + checks ratio [95%] | Exclusions |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for row in ratios:
        fit = "—" if row["fit_ratio"] is None else f"{row['fit_ratio']['median']:.3g}"
        total = "—" if row["ratio"] is None else f"{row['ratio']['median']:.3g}"
        if row["median_95"] is not None:
            total += f" [{row['median_95'][0]:.3g}, {row['median_95'][1]:.3g}]"
        comparisons.append(
            f"| {row['case']} | {row['population']} | {row['numerator']} / {row['denominator']} | {row['accepted_matched_pairs']}/10 | {fit} | {total} | {dict(row['excluded_counts']) or 'none'} |"
        )
    (HERE / "comparisons.md").write_text("\n".join(comparisons) + "\n")
    print(
        "records",
        len(records),
        "missing jobs",
        len(missing),
        "verification seconds",
        summary["additional_verification_s"],
        flush=True,
    )


if __name__ == "__main__":
    main()
