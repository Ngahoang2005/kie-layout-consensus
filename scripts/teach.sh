#!/usr/bin/env bash
# What makes the student better: the mean over box groupings, or any teacher? And does a second round help?
# Usage: scripts/teach.sh SEED OUT [kie.train flags]     One training at a time: each needs 50 GB or more.
# views: teacher. one: taught by its single pass. avg: by its mean over 20 groupings. avg2: taught by avg, again the mean.
# word0, word1, word2: the usual self-training with single words only. All students are trained in the same way (--soft).
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
T=${TMP_ROOT:-/tmp/teach} K=${FOLDS:-"0 1 2 3 4"}
ARGS=("$@")
mkdir -p "$O" "$T"
B=segment,word,ocr,paddle P=pool20_segment,pool20_word,pool20_ocr,pool20_paddle
train() {  # name, training views, test views, extra flags
  local name=$1_$f v=$2 e=$3 d="$O/$1_$f/seed${S}_fold$k" log="$T/$1_${f}_$k.txt"; shift 3
  [ -f "$d/result.json" ] && return 0
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$f" --train_views "$v" --ema 0.99 --paths --eval "$e" \
    "${ARGS[@]}" "$@" > "$log" 2>&1 || { tail -25 "$log"; return 1; }
  rm -f "$d/probs.npz"
  echo "$name fold $k, $(grep -oE '[0-9]+s$' "$log" | tail -1)"
  grep -E "^[a-z0-9_]+(:(cut20|best20))?@chain" "$log" | awk '{printf "  %s %s;", $1, $3} END {print ""}' | sed 's/@chain//g'
}
sets() {  # teacher, name of the sets, flags of make_sets
  local d="$T/$2/v3_$f/seed0_fold$k"
  rm -rf "$T/$2/v3_$f"; mkdir -p "$d"; cp "$O/$1_$f/seed${S}_fold$k/unlabelled.npz" "$d/"
  python scripts/make_sets.py "$T/$2" --frac "$f" --out "$T/$2" "${@:3}" | sed -n 1p
}
mean=(--mean_eval segment,ocr --mean_kinds cut)
save=(--save_probs --unlabelled_eval ocr,ocr_cut --noise_draws 19)
by_mean=(--boundary marginal --type marginal --label marginal)
by_one=(--boundary confidence --type confidence --label chain)
C=segment,word,ocr_cut
for f in ${FRACS:-0.25 0.1}; do for k in $K; do
  soft() { echo --semi pseudo --soft --pseudo "$T/$1/fold{fold}.npz"; }
  train views segment,word,ocr "$B,$P" "${save[@]}"
  sets views m1 "${by_mean[@]}"; sets views o1 "${by_one[@]}"
  train one $C "$B,$P" $(soft o1) "${mean[@]}"
  train avg $C "$B,$P" $(soft m1) "${mean[@]}" "${save[@]}"
  sets avg m2 "${by_mean[@]}"
  train avg2 $C "$B,$P" $(soft m2) "${mean[@]}"
  train word0 word word --save_probs --unlabelled_eval word
  sets word0 w1 "${by_one[@]}" --view word
  train word1 word word $(soft w1) --semi_views word,word --save_probs --unlabelled_eval word
  sets word1 w2 "${by_one[@]}" --view word
  train word2 word word $(soft w2) --semi_views word,word
  rm -f "$O"/*/seed*/unlabelled.npz
done; python scripts/pool_report.py "$O"; done
