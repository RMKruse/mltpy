"""Compare two corpus runs bit for bit (``np.array_equal``, NaN-aware)."""

from __future__ import annotations

import sys

import numpy as np


def main(before: str, after: str) -> int:
    a = np.load(before)
    b = np.load(after)
    keys_a, keys_b = set(a.files), set(b.files)
    bad = 0
    for key in sorted(keys_a ^ keys_b):
        print(f"only in {'before' if key in keys_a else 'after'}: {key}")
        bad += 1
    for key in sorted(keys_a & keys_b):
        x, y = a[key], b[key]
        same = (
            x.shape == y.shape
            and x.dtype == y.dtype
            and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
        )
        if not same:
            print(f"differs: {key}")
            bad += 1
    cases = {k.split("::")[0] for k in keys_a | keys_b}
    errors = sorted(k for k in keys_a if k.endswith("::error"))
    print(f"{len(cases)} cases, {len(keys_a & keys_b)} arrays compared, {bad} differ")
    for key in errors:
        print(f"fit raised (both runs compared): {key} -> {a[key]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
