"""Write #211 grid designs as CSV for the R scripts, with trust-constr's F.

    PYTHONPATH=src .venv/bin/python research/auglag-exp-interval-fallback/export.py \
        <out_dir> '<job>' ['<job>' ...]

A job is #211's design list ``[rows, order, qd, qs, n, offset, data, seed]``.
Each design gets ``<tag>.csv`` (``lo, hi, x1.., s1.., off``) and
``<tag>.json`` (job, support, trust-constr's mean NLL at production defaults).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "research" / "trust-constr-start-remeasure"))

import out_of_matrix as M  # noqa: E402


def tag(job):
    _, order, qd, qs, n, offset, _, seed = job
    return f"o{order}_q{qd}_s{qs}_n{n}_{offset}_{seed}"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for spec in sys.argv[2:]:
        job = json.loads(spec)
        _, order, qd, qs, n, offset, data, seed = job
        y, lo, hi, X, Xs, off, support = M.design(order, qd, qs, n, offset, data, seed)
        cols = [lo, hi] + [X[:, j] for j in range(qd)]
        names = ["lo", "hi"] + [f"x{j + 1}" for j in range(qd)]
        if Xs is not None:
            cols += [Xs[:, j] for j in range(qs)]
            names += [f"s{j + 1}" for j in range(qs)]
        cols.append(np.zeros(n) if off is None else off)
        names.append("off")
        np.savetxt(
            out / f"{tag(job)}.csv",
            np.column_stack(cols),
            delimiter=",",
            header=",".join(names),
            comments="",
            fmt="%.17g",
        )
        tc = M.worker(job + ["trust-constr"])
        meta = dict(
            job=job,
            support=list(support),
            tc_mean_nll=tc["mean_nll"],
            tc_accepted=tc["accepted"],
        )
        (out / f"{tag(job)}.json").write_text(json.dumps(meta))
        print(tag(job), tc["mean_nll"], tc["accepted"], flush=True)


if __name__ == "__main__":
    main()
