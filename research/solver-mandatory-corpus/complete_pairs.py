"""Fill cross-table feature pairs; retain the first campaign as immutable evidence."""

import itertools
import json

import numpy as np
import run as A

base = A.manifest()["cases"][:188]
eligible = [
    r
    for r in base
    if r["group"] not in ("contract", "historical_interactions") and r["seed"] == 0
]


def label(row):
    case = A.build(row)
    f = row["features"]
    inter = case.get("kind") == "interaction"
    n = case["y"].n
    b = case["basis"].y_basis if inter else case["basis"]
    design = (
        ("shift_scale" if case.get("X") is not None else "scale")
        if case.get("scaling") is not None
        else ("shift" if case.get("X") is not None else "none")
    )
    if inter:
        return dict(
            link=case["base_distribution"],
            offset=f.get("offset", "zero"),
            weights=f.get("weights", "unit"),
            n=n,
            order=b.order,
            dimension=f["dimension"],
            scale=f["scale"],
            xbasis=f["xbasis"],
        )
    return dict(
        link=case["base_distribution"],
        observation=f.get("observation", "right"),
        design=design,
        offset=f.get("offset", "zero"),
        weights=f.get("weights", "unit"),
        n=n,
        order=b.order,
        dimension="none"
        if design == "none"
        else ("high" if case["X"] is not None and case["X"].shape[1] > 2 else "low"),
        conditioning=f.get("conditioning", "mild") if design != "none" else "none",
        severity=f.get("severity", "mild")
        if f.get("observation", "right") in ("right", "left")
        else "none",
    )


levels = dict(
    link=list(A.ck._DISTS),
    observation=[
        "exact",
        "right",
        "left",
        "interval",
        "trunc_left",
        "trunc_right",
        "trunc_two",
    ],
    design=["none", "shift", "scale", "shift_scale"],
    offset=["zero", "pos", "neg", "varying"],
    weights=["unit", "nonuniform"],
    n=[100, 1000, 10000],
    order=[2, 4, 8],
    dimension=["none", "low", "high"],
    conditioning=["none", "mild", "collinear"],
    severity=["none", "mild", "heavy"],
)


def valid(r):
    if r["observation"].startswith("trunc") and r["design"] in ("scale", "shift_scale"):
        return False
    if r["design"] == "none":
        if r["dimension"] != "none" or r["conditioning"] != "none":
            return False
    elif r["dimension"] == "none" or r["conditioning"] == "none":
        return False
    if r["design"] == "scale" and r["dimension"] != "low":
        return False  # high dimension here is the shift design, scale is 1 column
    return (r["observation"] in ("right", "left")) == (r["severity"] != "none")


structural = [
    dict(
        zip(
            ("observation", "design", "dimension", "conditioning", "severity"),
            v,
            strict=True,
        )
    )
    for v in itertools.product(
        *(
            levels[k]
            for k in ("observation", "design", "dimension", "conditioning", "severity")
        )
    )
]
structural = [r for r in structural if valid(r)]
rng = np.random.default_rng(172)
candidates = []
for _ in range(6000):
    r = {k: values[int(rng.integers(len(values)))] for k, values in levels.items()}
    r.update(structural[int(rng.integers(len(structural)))])
    candidates.append(r)


def exclusion_reason(kind, pair):
    values = dict(pair)
    if kind == "interaction":
        return "scaled exponential interactions rejected (ADR 0003)"
    observation, design = values.get("observation"), values.get("design")
    if observation and observation.startswith("trunc") and design:
        return "scale/truncation gradient broken; separate contract probes"
    if "severity" in values:
        return (
            "severity applies to the left/right censoring representatives; "
            "exact/interval/truncation representatives use 'none'"
        )
    return (
        "dimension and conditioning are inapplicable without a covariate; "
        "high dimension denotes the shift design, scale-only has one column"
    )


def fill(kind, candidates, levels, initial, feasible):
    all_pairs = set()
    for a, b in itertools.combinations(levels, 2):
        all_pairs |= {
            tuple(sorted(((a, x), (b, y)))) for x in levels[a] for y in levels[b]
        }
    universe = {p for p in all_pairs if feasible(dict(p))}
    candidate_pairs = [A.pairs(r) for r in candidates]
    assert set().union(*candidate_pairs) == universe
    witnesses = {}
    for name, r in initial:
        witnesses.update({p: name for p in A.pairs(r) if p in universe})
    missing = universe - witnesses.keys()
    selected = []
    while missing:
        i = max(range(len(candidates)), key=lambda i: len(candidate_pairs[i] & missing))
        name = f"joint_{kind}_{len(selected):02d}_s0"
        selected.append((name, candidates[i]))
        witnesses.update({p: name for p in candidate_pairs[i] & missing})
        missing -= candidate_pairs[i]
    return selected, dict(
        levels=levels,
        coverage=[dict(pair=p, witness=witnesses[p]) for p in sorted(universe)],
        excluded=[
            dict(
                pair=p,
                reason=exclusion_reason(kind, p),
            )
            for p in sorted(all_pairs - universe)
        ],
    )


def shift_feasible(pair):
    relevant = {k: v for k, v in pair.items() if k in structural[0]}
    return any(all(r[k] == v for k, v in relevant.items()) for r in structural)


shift_rows, shift_coverage = fill(
    "shift",
    candidates,
    levels,
    [(r["name"], label(r)) for r in eligible if r["group"] != "interactions"],
    shift_feasible,
)

il = dict(
    link=list(A.ck._DISTS),
    offset=levels["offset"],
    weights=levels["weights"],
    n=levels["n"],
    order=levels["order"],
    dimension=[2, 4],
    scale=[False, True],
    xbasis=["bernstein", "categorical"],
)
ic = [dict(zip(il, v, strict=True)) for v in itertools.product(*il.values())]
ic = [r for r in ic if not (r["link"] == "exponential" and r["scale"])]
ir, interaction_coverage = fill(
    "interaction",
    ic,
    il,
    [(r["name"], label(r)) for r in eligible if r["group"] == "interactions"],
    lambda p: not (p.get("link") == "exponential" and p.get("scale")),
)

extra = []
for name, f in shift_rows:
    features = dict(f, dimension=6 if f["dimension"] == "high" else 1)
    for seed in (0, 1, 2):
        extra.append(
            dict(
                name=name[:-1] + str(seed),
                group="features",
                features=features,
                seed=seed,
            )
        )
for name, f in ir:
    for seed in (0, 1, 2):
        features = dict(
            f, observation="exact", design="scale" if f["scale"] else "none"
        )
        extra.append(
            dict(
                name=name[:-1] + str(seed),
                group="interactions",
                features=features,
                seed=seed,
            )
        )
(A.HERE / "extra_cases.json").write_text(json.dumps(extra, indent=1))
(A.HERE / "joint_pairs.json").write_text(
    json.dumps(dict(shift=shift_coverage, interaction=interaction_coverage), indent=1)
)
print(
    f"Added {len(extra)} cases: {len(shift_rows)} shift and "
    f"{len(ir)} interaction designs × 3 seeds"
)
