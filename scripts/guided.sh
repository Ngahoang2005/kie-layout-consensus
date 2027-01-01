#!/usr/bin/env bash
# Chosen cuts against random cuts with the same number of passes (kie/regroup.py).
# Usage: scripts/guided.sh SEED OUT [kie.train flags]
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
T=${TMP_ROOT:-/tmp/guided} K=${FOLDS:-"0 1 2 3 4"} KINDS=cut,sure,post,unsure,against
mkdir -p "$O" "$T"
for k in $K; do for f in 1 0.25; do
  d="$O/cuts_$f/seed${S}_fold$k" log="$T/cuts_$f$k.txt"
  [ -f "$d/result.json" ] && continue
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$f" --train_views segment,word,ocr_cut --ema 0.99 --paths --eval segment,ocr \
    --mean_eval segment,word,ocr,paddle --mean_kinds $KINDS "$@" > "$log" 2>&1 || { tail -25 "$log"; exit 1; }
  echo "cuts_$f fold $k"
  for m in cut1 cut3 cut5 cut20 post3 post5 post20 unsure5 unsure20 against5 against20 sure20; do
    echo "  $m: $(grep -E "^(segment|word|ocr|paddle):$m@chain" "$log" | awk '{printf "%s ", $3}')"
  done
done; done
python scripts/guided_report.py "$O"
