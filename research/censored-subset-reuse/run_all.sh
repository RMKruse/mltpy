#!/bin/sh
# Reproduce the #220 benchmark: every workload and mode, before and after.
# usage: PY=/path/to/.venv/bin/python BEFORE=/path/to/baseline/src \
#        sh research/censored-subset-reuse/run_all.sh
# BEFORE is a source tree of the baseline revision, e.g.
#   git archive 65ba1a4 src | tar -x -C /tmp/baseline
# Resumable: an existing result file is skipped (delete results/ to rerun).
set -eu
PY=${PY:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
AFTER=${AFTER:-$(cd "$HERE/../../src" && pwd)}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1
cd "$HERE"
mkdir -p results
for w in $(PYTHONPATH="$AFTER" "$PY" bench.py list); do
  for mode in time profile memory; do
    for label in before after; do
      if [ "$label" = before ]; then src=$BEFORE; else src=$AFTER; fi
      out="results/$w.$mode.$label.json"
      [ -f "$out" ] || PYTHONPATH="$src" "$PY" bench.py "$mode" "$w" "$out" "$label"
    done
  done
done
"$PY" summarize.py
