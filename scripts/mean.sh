#!/usr/bin/env bash
# Does one model gain from averaging its prediction over box groupings, and can a student learn that average?
# Usage: scripts/mean.sh SEED OUT [kie.train flags]    FRAC=0.25 KEEP=0.85
# One training at a time: each needs about 50 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
F=${FRAC:-0.25} P=${KEEP:-0.85} T=${TMP_ROOT:-/tmp/mean} K=${FOLDS:-"0 1 2 3 4"}
ARGS=("$@")
mkdir -p "$O" "$T"
train() {  # name, fold, label share, extra flags; the full log is kept
  local name=$1 k=$2 f=$3 d="$O/$1/seed${S}_fold$2"; shift 3
  [ -f "$d/result.json" ] && return 0
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$f" --train_views segment,word,ocr_cut --ema 0.99 \
    --paths --eval segment,word,ocr,paddle --mean_eval segment,word,ocr,paddle "${ARGS[@]}" "$@" > "$T/$name$k.txt" 2>&1 || { tail -25 "$T/$name$k.txt"; return 1; }
  echo "$name fold $k, $(grep -oE '^(step 1000|step [0-9]+) .* [0-9]+s$' "$T/$name$k.txt" | tail -1 | awk '{print $NF}')"
  for m in cut1 cut5 cut20 drop5 drop20; do
    echo "  $m: $(grep -E "^(segment|word|ocr|paddle):$m@chain" "$T/$name$k.txt" | awk '{printf "%s ", $3}')"
  done
}
sets() { python scripts/make_sets.py "$T" --frac "$F" --boundary "$2" --type "$2" --label "$3" --keep "$P" --out "$T/$1"; }
for k in $K; do
  d="$T/v3_$F/seed0_fold$k"
  [ -f "$d/unlabelled.npz" ] && continue
  train labelled_only "$k" "$F" --save_probs --unlabelled_eval ocr,ocr_cut --noise_draws 19
  mkdir -p "$d"; mv "$O/labelled_only/seed${S}_fold$k/unlabelled.npz" "$d/"; rm -f "$O/labelled_only/seed${S}_fold$k/probs.npz"
done
sets confidence confidence single
sets recuts recuts single
sets marginal marginal marginal
for k in $K; do
  for n in recuts marginal confidence; do train "$n" "$k" "$F" --semi pseudo --pseudo "$T/$n/fold{fold}.npz"; done
  train soft "$k" "$F" --semi pseudo --pseudo "$T/marginal/fold{fold}.npz" --soft
  train full "$k" 1
done
python scripts/mean_report.py "$O"
