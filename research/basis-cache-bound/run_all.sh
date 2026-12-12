#!/bin/sh
# Acceptance measurement for #219: parent commit vs branch, one process per
# (revision, workload), interleaved per workload so load drift hits both.
#
#   PY=/path/to/.venv/bin/python BASE_SRC=/path/to/parent/src sh run_all.sh
#
# BASE_SRC is the parent's src/ tree, e.g.
#   git archive <parent> src | tar -x -C "$TMP/base"   (BASE_SRC=$TMP/base/src)
# Resumable: existing result files are skipped.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PY:?set PY to the venv python}
BASE_SRC=${BASE_SRC:?set BASE_SRC to the parent src tree}
REPS=${REPS:-5}
OUT="$HERE/results"
i=0
for cell in $(PYTHONPATH="$REPO/src" "$PY" "$HERE/harness.py" list); do
  if [ $((i % 2)) -eq 0 ]; then order="base branch"; else order="branch base"; fi
  for rev in $order; do
    if [ "$rev" = base ]; then src="$BASE_SRC"; else src="$REPO/src"; fi
    f="$OUT/fit/$rev/$cell.json"
    [ -f "$f" ] && continue
    echo "$(date +%T) $rev $cell"
    PYTHONPATH="$src" "$PY" "$HERE/harness.py" fit --workload "$cell" --reps "$REPS" --out "$f"
  done
  i=$((i + 1))
done
for rev in base branch; do
  if [ "$rev" = base ]; then src="$BASE_SRC"; else src="$REPO/src"; fi
  f="$OUT/predict/$rev.json"
  [ -f "$f" ] && continue
  echo "$(date +%T) $rev predict"
  PYTHONPATH="$src" "$PY" "$HERE/harness.py" predict --out "$f"
done
