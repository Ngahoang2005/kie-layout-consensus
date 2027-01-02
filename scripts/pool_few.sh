#!/usr/bin/env bash
# scripts/pool.sh with few labels only and the strongest usual training as teacher: three kinds of boxes, never cut.
# Usage: scripts/pool_few.sh SEED OUT [kie.train flags]     One training at a time: each needs 50 GB or more.
# Students of the mean of 20 passes: views (never cut), cuts (one random grouping per pass), word, pair, pool (8 in one pass).
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
T=${TMP_ROOT:-/tmp/few} K=${FOLDS:-"0 1 2 3 4"}
ARGS=("$@")
mkdir -p "$O" "$T"
of() { echo "$1_segment,$1_word,$1_ocr,$1_paddle"; }
B=segment,word,ocr,paddle
train() {  # name, fold, label share, training views, test views, extra flags
  local name=$1_$3 k=$2 f=$3 v=$4 e=$5 d="$O/$1_$3/seed${S}_fold$2" log="$T/$1_$3_$2.txt"; shift 5
  [ -f "$d/result.json" ] && return 0
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$f" --train_views "$v" --ema 0.99 --paths --eval "$e" \
    "${ARGS[@]}" "$@" > "$log" 2>&1 || { tail -25 "$log"; return 1; }
  echo "$name fold $k, $(grep -oE '[0-9]+s$' "$log" | tail -1)"
  grep -E "^[a-z0-9_]+(:(cut20|cut5|best20))?@chain" "$log" | awk '{printf "  %s %s;", $1, $3} END {print ""}' | sed 's/@chain//g'
}
mean=(--mean_eval segment,ocr --mean_kinds cut)
for f in ${FRACS:-0.25 0.1}; do for k in $K; do
  d="$T/v3_$f/seed0_fold$k"
  if [ ! -f "$d/unlabelled.npz" ]; then
    train views "$k" "$f" segment,word,ocr "$B,$(of pool20)" "${mean[@]}" --save_probs --unlabelled_eval ocr,ocr_cut --noise_draws 19
    mkdir -p "$d"; mv "$O/views_$f/seed${S}_fold$k/unlabelled.npz" "$d/"; rm -f "$O/views_$f/seed${S}_fold$k/probs.npz"
  fi
  rm -rf "$T/one"; mkdir -p "$T/one/v3_$f"; cp -r "$d" "$T/one/v3_$f/"
  python scripts/make_sets.py "$T/one" --frac "$f" --boundary marginal --type marginal --label marginal --out "$T/sets" | sed -n 1p
  soft=(--semi pseudo --soft --pseudo "$T/sets/fold{fold}.npz")
  train soft_views "$k" "$f" segment,word,ocr "$B,$(of pool20)" "${soft[@]}" "${mean[@]}" --semi_views ocr,ocr
  train soft_cuts "$k" "$f" segment,word,ocr_cut "$B,$(of pool20)" "${soft[@]}" "${mean[@]}"
  train soft_word "$k" "$f" word word "${soft[@]}" --semi_views word,word
  train soft_pair "$k" "$f" pair_segment,word,pairc_ocr "$(of pair)" "${soft[@]}" --semi_views ocr,pairc_ocr
  train soft_pool "$k" "$f" "$(of pool8 | cut -d, -f1-3)" "$(of pool8)" "${soft[@]}" --semi_views ocr,pool8_ocr
done; python scripts/pool_report.py "$O"; done
