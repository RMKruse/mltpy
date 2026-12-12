#!/bin/sh
# Reproduce ticket #289. One process per workload and mode, run serially.
# Resumable: a workload whose result file exists is skipped (delete results/
# for a clean run).
set -eu
PY=${PY:-python}
cd "$(dirname "$0")"
for w in $("$PY" harness.py list); do
  [ -f "results/fit/$w.json" ] || \
    "$PY" harness.py fit --workload "$w" --out "results/fit/$w.json"
  [ -f "results/mem/$w.json" ] || \
    "$PY" harness.py memory --workload "$w" --policies current,local,bypass \
      --out "results/mem/$w.json"
done
[ -f results/evict.json ] || "$PY" harness.py evict --out results/evict.json
# Assembled working set per fit, then the smallest budget / threshold per
# workload (bisection on hits and misses; traffic only, not timing).
[ -f results/asmset.json ] || "$PY" harness.py asmset --out results/asmset.json
for w in $("$PY" harness.py list); do
  case "$w" in profile_*) continue ;; esac
  [ -f "results/minsize/$w.json" ] || \
    "$PY" harness.py minsize --workload "$w" --out "results/minsize/$w.json"
done
"$PY" summarize.py
