#!/usr/bin/env bash
# Self-training that averages over box groupings, two rounds, against its controls.
# Usage: scripts/marginal.sh SEED OUT [kie.train flags]    FRAC=0.25 KEEP=0.7
# Every way shares the averaged weights and the training boxes. One training at a time: each needs about 50 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1 O=$2; shift 2
F=${FRAC:-0.25} T=${TMP_ROOT:-/tmp/marginal} K=${FOLDS:-"0 1 2 3 4"}
mkdir -p "$O" "$T"
train() {  # name, fold, extra flags; the full log is kept
  local d="$O/$1/seed${S}_fold$2"; local name=$1 k=$2; shift 2
  [ -f "$d/result.json" ] && return 0
  python -m kie.train --out "$d" --seed "$S" --fold "$k" --label_frac "$F" --train_views segment,word,ocr_cut --ema 0.99 \
    --paths --eval segment,word,ocr,paddle "$@" > "$T/$name$k.txt" 2>&1 || { tail -25 "$T/$name$k.txt"; return 1; }
  echo "$name fold $k: $(grep -E '^(segment|word|ocr|paddle)@chain' "$T/$name$k.txt" | awk '{printf "%s ", $3}')"
}
student() { local n=$1 k=$2 sets=$3; shift 3; train "$n" "$k" --semi pseudo --pseudo "$sets/fold{fold}.npz" --noise_draws 2 "${ARGS[@]}" "$@"; }
teach() {  # the predictions of a finished run, where make_sets.py looks for them
  mkdir -p "$T/$2/v3_$F/seed0_fold$3"; mv "$O/$1/seed${S}_fold$3/unlabelled.npz" "$T/$2/v3_$F/seed0_fold$3/"; rm -f "$O/$1/seed${S}_fold$3/probs.npz"
}
sets() { python scripts/make_sets.py "$T/$1" --frac "$F" --boundary "$3" --type "$3" --label "$4" --keep "$5" --out "$T/$2"; }
ARGS=("$@")
SAVE=(--save_probs --unlabelled_eval ocr,ocr_cut --noise_draws 19)
for k in $K; do [ -f "$T/one/v3_$F/seed0_fold$k/unlabelled.npz" ] || { train labelled_only "$k" "${SAVE[@]}" "$@"; teach labelled_only one "$k"; }; done
P=${KEEP:-0.7}
sets one confidence confidence single "$P"
sets one recuts recuts single "$P"
sets one marginal marginal marginal "$P"
sets one marginal85 marginal marginal 0.85
sets one chained marginal chain "$P"  # same filter, labels from one grouping
for k in $K; do for n in confidence recuts marginal chained marginal85; do
  more=(); [[ $n = marginal || $n = confidence ]] && more=("${SAVE[@]}")
  student "$n" "$k" "$T/$n" ${more[@]+"${more[@]}"}
done; teach marginal two "$k"; teach confidence twoc "$k"; done
sets two marginal_2 marginal marginal "$P"
sets twoc confidence_2 confidence single "$P"
for k in $K; do for n in marginal_2 confidence_2; do student "$n" "$k" "$T/$n"; done; done
python scripts/summarize.py "$O" --method marginal
python scripts/summarize.py "$O" --method marginal_2 | grep " vs "
