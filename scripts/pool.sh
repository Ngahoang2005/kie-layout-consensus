#!/usr/bin/env bash
# One pass over several groupings at once (pool views) against its controls, and two cheap checks on a usual model.
# Usage: scripts/pool.sh SEED OUT [kie.train flags]     One training at a time: each needs 50 GB or more.
# cuts: one grouping per pass, drawn at random in training. word: single words only. pair: word box and engine box.
# pool: the boxes of the view and 7 random recuts. The same with 25% labels, taught by the mean of 20 passes of cuts_0.25.
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
T=${TMP_ROOT:-/tmp/pool} K=${FOLDS:-"0 1 2 3 4"} F=${FRAC:-0.25}
ARGS=("$@")
mkdir -p "$O" "$T"
of() { echo "$1_segment,$1_word,$1_ocr,$1_paddle"; }
B=segment,word,ocr,paddle
train() {  # name, fold, label share, training views, test views, extra flags
  local name=$1 k=$2 f=$3 v=$4 e=$5 d="$O/$1/seed${S}_fold$2" log="$T/$1$2.txt"; shift 5
  [ -f "$d/result.json" ] && return 0
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$f" --train_views "$v" --ema 0.99 --paths --eval "$e" \
    "${ARGS[@]}" "$@" > "$log" 2>&1 || { tail -25 "$log"; return 1; }
  echo "$name fold $k, $(grep -oE '[0-9]+s$' "$log" | tail -1)"
  grep -E "^[a-z0-9_]+(:(cut20|cut5|best20|post5|unsure5|against5|sure5))?@chain" "$log" | awk '{printf "  %s %s;", $1, $3} END {print ""}' | sed 's/@chain//g'
}
for k in $K; do
  train cuts_1 "$k" 1 segment,word,ocr_cut "$B,$(of pool20)" --mean_eval $B --mean_kinds cut,sure,post,unsure,against
  train word_1 "$k" 1 word word
  train pair_1 "$k" 1 pair_segment,word,pairc_ocr "$(of pair)"
  train pool_1 "$k" 1 "$(of pool8 | cut -d, -f1-3)" "$(of pool8)"
  d="$T/v3_$F/seed0_fold$k"
  if [ ! -f "$d/unlabelled.npz" ]; then
    train cuts_few "$k" "$F" segment,word,ocr_cut "$B" --mean_eval $B --mean_kinds cut --save_probs --unlabelled_eval ocr,ocr_cut --noise_draws 19
    mkdir -p "$d"; mv "$O/cuts_few/seed${S}_fold$k/unlabelled.npz" "$d/"; rm -f "$O/cuts_few/seed${S}_fold$k/probs.npz"
  fi
  rm -rf "$T/one"; mkdir -p "$T/one/v3_$F"; cp -r "$d" "$T/one/v3_$F/"
  python scripts/make_sets.py "$T/one" --frac "$F" --boundary marginal --type marginal --label marginal --out "$T/sets" | sed -n 1p
  soft=(--semi pseudo --soft --pseudo "$T/sets/fold{fold}.npz")
  train soft_cuts "$k" "$F" segment,word,ocr_cut "$B" "${soft[@]}" --mean_eval $B --mean_kinds cut
  train soft_word "$k" "$F" word word "${soft[@]}" --semi_views word,word
  train soft_pair "$k" "$F" pair_segment,word,pairc_ocr "$(of pair)" "${soft[@]}" --semi_views ocr,pairc_ocr
  train soft_pool "$k" "$F" "$(of pool8 | cut -d, -f1-3)" "$(of pool8)" "${soft[@]}" --semi_views ocr,pool8_ocr
done
python scripts/pool_report.py "$O"
