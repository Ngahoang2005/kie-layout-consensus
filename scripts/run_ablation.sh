#!/usr/bin/env bash
# Usage: scripts/run_ablation.sh OUT_DIR [extra kie.train flags]
#   dev round:   scripts/run_ablation.sh runs/dev --holdout 30
#   final round: scripts/run_ablation.sh runs/test
# RUNS picks a set of runs: main (default) or boundary.
# Finished runs are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$1; shift
SEEDS=${SEEDS:-"0 1 2 3 4"}
LAM=${LAM:-1.0}
run() {
  local name=$1 seed=$2; shift 2
  [ -f "$OUT/$name/seed$seed/result.json" ] && return
  python -m kie.train --out "$OUT/$name/seed$seed" --seed "$seed" "$@"
}
for s in $SEEDS; do
  if [ "${RUNS:-main}" = boundary ]; then
    run boundary_ce        "$s" --train_views segment,boundary "$@"
    run boundary_consensus "$s" --train_views segment,boundary --lam "$LAM" "$@"
    run random_consensus   "$s" --train_views segment,random_boundary --lam "$LAM" "$@"
    continue
  fi
  run baseline_segment "$s" --train_views segment "$@"
  run baseline_word    "$s" --train_views word "$@"
  run augment          "$s" --train_views segment,word --sample_one "$@"
  run rdrop_segment    "$s" --train_views segment,segment --lam "$LAM" "$@"
  run two_views        "$s" --train_views segment,word "$@"
  run consensus        "$s" --train_views segment,word --lam "$LAM" "$@"
done
python scripts/summarize.py "$OUT"
