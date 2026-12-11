#!/bin/sh
# Reproduce ticket #288. Each mode runs in its own process (~1 min in all).
set -eu
PY=${PY:-python}
cd "$(dirname "$0")"
"$PY" harness.py inserts   --out results/inserts.json
"$PY" harness.py retention --out results/retention.json
"$PY" harness.py hits      --out results/hits.json
"$PY" summarize.py
