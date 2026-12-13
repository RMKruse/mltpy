#!/bin/sh
# Reproduce the #300 measurements: #220's fit benchmark in time mode on three
# workloads, and the per-evaluation microbenchmark, before and after.
# usage: PY=/path/to/.venv/bin/python BEFORE=/path/to/baseline/src \
#        sh research/censored-design-evaluator/run_all.sh
# BEFORE is a source tree of the baseline revision, e.g.
#   git archive 7ee05c0 src | tar -x -C /tmp/baseline
# Each fit workload runs ROUNDS rounds, alternating before and after, so slow
# drift in machine load hits both sides alike. Resumable: an existing result
# file is skipped (delete results/ to rerun).
set -eu
PY=${PY:-python}
ROUNDS=${ROUNDS:-5}
HERE=$(cd "$(dirname "$0")" && pwd)
AFTER=${AFTER:-$(cd "$HERE/../../src" && pwd)}
BENCH="$HERE/../censored-subset-reuse/bench.py"
# The thread settings of #220's run_all.sh.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1
cd "$HERE"
mkdir -p results
for w in boxcox_interval_5000 coxph_right_5000 coxph_truncated_2000; do
  r=1
  while [ "$r" -le "$ROUNDS" ]; do
    for label in before after; do
      if [ "$label" = before ]; then src=$BEFORE; else src=$AFTER; fi
      out="results/$w.time.$label.r$r.json"
      [ -f "$out" ] || PYTHONPATH="$src" "$PY" "$BENCH" time "$w" "$out" "$label"
    done
    r=$((r + 1))
  done
done
for label in before after; do
  if [ "$label" = before ]; then src=$BEFORE; else src=$AFTER; fi
  out="results/micro.$label.json"
  [ -f "$out" ] || PYTHONPATH="$src" "$PY" micro.py "$out" "$label"
done
"$PY" summarize.py > results/summary.md
cat results/summary.md
