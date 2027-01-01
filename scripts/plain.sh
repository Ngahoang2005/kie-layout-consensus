#!/usr/bin/env bash
# What the averaging gains on models trained the usual way, and with which rate of cuts.
# Usage: scripts/plain.sh SEED OUT [kie.train flags]
# plain: annotated segments only; views: segments, words and Tesseract boxes, never cut; cuts: as in scripts/mean.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
T=${TMP_ROOT:-/tmp/plain} K=${FOLDS:-"0 1 2 3 4"}
mkdir -p "$O" "$T"
for k in $K; do for f in 1 0.25; do for n in plain views cuts; do
  case $n in plain) v=segment;; views) v=segment,word,ocr;; cuts) v=segment,word,ocr_cut;; esac
  d="$O/${n}_$f/seed${S}_fold$k" log="$T/${n}_$f$k.txt"
  [ -f "$d/result.json" ] && continue
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$f" --train_views "$v" --ema 0.99 --paths --eval segment,ocr \
    --mean_eval segment,word,ocr,paddle --mean_kinds cut,cut10,cut50 "$@" > "$log" 2>&1 || { tail -25 "$log"; exit 1; }
  echo "${n}_$f fold $k"
  for m in cut1 cut5 cut20 cut10x20 cut50x20; do
    echo "  $m: $(grep -E "^(segment|word|ocr|paddle):$m@chain" "$log" | awk '{printf "%s ", $3}')"
  done
done; done; done
MODES=cut1,cut5,cut20,cut10x20,cut50x20 python scripts/mean_report.py "$O"
