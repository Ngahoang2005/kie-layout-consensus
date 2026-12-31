#!/usr/bin/env bash
# Usage: scripts/run_ablation.sh OUT_DIR [extra kie.train flags]
#   dev round:   scripts/run_ablation.sh runs/dev --holdout 30
#   final round: scripts/run_ablation.sh runs/test
#   5-fold round: RUNS=cv scripts/run_ablation.sh runs/cv
# RUNS picks a set of runs: main (default), boundary, or, with 5 folds in
# the training set, cv, robust (one test per kind of box error)
# links (joint types and links, kie/links.py) paths (decoding, kie/paths.py)
# engines (train on or like one OCR engine, test on two or, with EVAL, three)
# and cord (the same on CORD, see scripts/make_cord.py).
# and why (which box errors cost what, for five kinds of training boxes).
# agree and words save word probabilities for scripts/agreement.py.
# (scripts/filters.py compares perturbations of the boxes with dropout on the runs of few)
# few trains on 10, 25 and 50% of the labels.
# semi compares the ways to learn from the other pages at one level FRAC; SETS holds the output of
# scripts/make_sets.py, one folder per rule.
# ONLY="name name" keeps only those runs.
# Finished runs are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$1; shift
SEEDS=${SEEDS:-"0 1 2 3 4"}
LAM=${LAM:-1.0}
run() {
  local name=$1 seed=$2; shift 2
  [[ -z "${ONLY:-}" || " $ONLY " == *" $name "* ]] || return 0
  [ -f "$OUT/$name/seed$seed/result.json" ] && return 0
  python -m kie.train --out "$OUT/$name/seed$seed" --seed "$seed" "$@"
}
run_fold() {
  local name=$1 seed=$2 fold=$3; shift 3
  [[ -z "${ONLY:-}" || " $ONLY " == *" $name "* ]] || return 0
  [ -f "$OUT/$name/seed${seed}_fold$fold/result.json" ] && return 0
  python -m kie.train --out "$OUT/$name/seed${seed}_fold$fold" --seed "$seed" --fold "$fold" "$@"
}
if [ "${RUNS:-main}" = robust ]; then
  E="segment,word,line,ocr,noisy,split,jitter,merge"
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    run_fold baseline_segment "$s" "$k" --train_views segment --eval "$E" "$@"
    run_fold augment          "$s" "$k" --train_views segment,word --sample_one --eval "$E" "$@"
    run_fold noisy_consensus  "$s" "$k" --train_views segment,noisy --lam "$LAM" --eval "$E" "$@"
    run_fold random_ce        "$s" "$k" --train_views segment,random_boundary --eval "$E" "$@"
    run_fold random_consensus "$s" "$k" --train_views segment,random_boundary --lam "$LAM" --eval "$E" "$@"
  done; done
  exit
fi
if [ "${RUNS:-main}" = links ]; then
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    run_fold baseline_segment "$s" "$k" --train_views segment --eval segment --save_spans "$@"
    run_fold links "$s" "$k" --train_views segment --link "${LINK:-0.5}" --eval segment --save_spans "$@"
  done; done
  exit
fi
if [ "${RUNS:-main}" = engines ]; then
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    for r in baseline_segment:segment random_ce:segment,random_boundary ocr_ce:segment,ocr channel_ce:segment,channel; do
      run_fold "${r%%:*}" "$s" "$k" --train_views "${r#*:}" --paths --eval "${EVAL:-segment,ocr,paddle}" "$@"
    done
  done; done
  exit
fi
if [ "${RUNS:-main}" = why ]; then  # train on boxes A, test on boxes B, one kind of box error at a time
  E="segment,word,ocr,paddle,ocr_group,paddle_group,split,jitter,merge"
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    for r in baseline_segment:segment random_ce:segment,random_boundary word_ce:segment,word ocr_ce:segment,ocr paddle_ce:segment,paddle; do
      run_fold "${r%%:*}" "$s" "$k" --train_views "${r#*:}" --paths --save_spans --noise_draws 2 --eval "$E" "$@"
    done
  done; done
  exit
fi
if [ "${RUNS:-main}" = few ]; then  # few labelled pages; run once per backbone, then scripts/pseudo_labels.py
  for f in ${FRACS:-0.1 0.25 0.5}; do for s in $SEEDS; do for k in 0 1 2 3 4; do
    run_fold "${NAME:-model}_$f" "$s" "$k" --label_frac "$f" --train_views segment,word --paths --save_probs --noise_draws 3 \
      --eval segment,word,ocr,paddle --unlabelled_eval word,ocr,paddle,doctr,ocr_cut "$@"
  done; done; done
  exit
fi
if [ "${RUNS:-main}" = semi ]; then
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    for m in fixmatch freematch crmsp simmatch; do
      run_fold "$m" "$s" "$k" --label_frac "${FRAC:-0.25}" --semi "$m" --train_views segment,word --paths --noise_draws 2 --eval segment,word,ocr,paddle "$@"
    done
    # the averaged model without other pages: what the averaging brings on its own
    run_fold labelled_ema "$s" "$k" --label_frac "${FRAC:-0.25}" --train_views segment,word --paths --noise_draws 2 --eval segment,word,ocr,paddle --ema 0.99 "$@"
    # the labelled pages with the boxes that the other methods see on the pages without labels
    run_fold labelled_cut "$s" "$k" --label_frac "${FRAC:-0.25}" --train_views segment,word,ocr_cut --paths --noise_draws 2 --eval segment,word,ocr,paddle "$@"
    for d in "${SETS:-none}"/*/; do
      [ -f "$d/fold$k.npz" ] || continue
      run_fold "pseudo_$(basename "$d")" "$s" "$k" --label_frac "${FRAC:-0.25}" --semi pseudo --pseudo "${d}fold{fold}.npz" --train_views segment,word --paths --noise_draws 2 --eval segment,word,ocr,paddle "$@"
    done
    # swaps (kie/swap.py): the rule under test, as many bands at random, and labelled pages only
    if [ -f "${SETS:-none}/recuts/fold$k.npz" ]; then
      P="--label_frac ${FRAC:-0.25} --train_views segment,word --paths --noise_draws 2 --eval segment,word,ocr,paddle"
      for r in ${SWAPS:-0.4}; do
        run_fold "swap_doubt_$r"    "$s" "$k" $P --semi pseudo --pseudo "$SETS/recuts/fold{fold}.npz" --swap "$r" "$@"
        run_fold "swap_random_$r"   "$s" "$k" $P --semi pseudo --pseudo "$SETS/recuts/fold{fold}.npz" --swap "$r" --swap_by random "$@"
        # the same rate, but confidence says which bands go; and trusted bands put into labelled pages
        [ -f "$SETS/confidence/fold$k.npz" ] && run_fold "swap_confidence_$r" "$s" "$k" $P --semi pseudo --pseudo "$SETS/recuts/fold{fold}.npz" --swap "$r" --swap_judge "$SETS/confidence/fold{fold}.npz" "$@"
        run_fold "swap_reverse_$r"  "$s" "$k" $P --semi pseudo --pseudo "$SETS/recuts/fold{fold}.npz" --swap "$r" --swap_by random --swap_into labelled "$@"
        run_fold "swap_labelled_$r" "$s" "$k" $P --semi labelled --swap "$r" --swap_by random "$@"
      done
    fi
  done; done
  exit
fi
if [ "${RUNS:-main}" = words ]; then  # the control for agree: engine boxes split into words, one pass
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    run_fold word_ce "$s" "$k" --train_views segment,word --paths --save_probs --noise_draws 2 --eval segment,word,ocr,paddle,doctr,ocr_cut,paddle_cut,doctr_cut,ocr_word,paddle_word,doctr_word "$@"
  done; done
  exit
fi
if [ "${RUNS:-main}" = agree ]; then  # word probabilities under several engines, for scripts/agreement.py
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    for r in baseline_segment:segment random_ce:segment,random_boundary ocr_ce:segment,ocr; do
      run_fold "${r%%:*}" "$s" "$k" --train_views "${r#*:}" --paths --save_probs --noise_draws 2 --eval segment,word,ocr,paddle,doctr,ocr_cut,paddle_cut,doctr_cut "$@"
    done
  done; done
  exit
fi
if [ "${RUNS:-main}" = cord ]; then  # one split: 100 training pages held out, or pass --holdout 0 for the test pages
  for s in $SEEDS; do
    for r in baseline_segment:segment random_ce:segment,random_boundary ocr_ce:segment,"${ENGINE:-paddle}" channel_ce:segment,channel; do
      run "${r%%:*}" "$s" --holdout 100 --train_views "${r#*:}" --channel_from "${ENGINE:-paddle}" --paths --eval segment,word,ocr,paddle "$@"
    done
  done
  exit
fi
if [ "${RUNS:-main}" = paths ]; then
  E="segment,word,ocr,noisy,merge"
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    run_fold baseline_segment "$s" "$k" --train_views segment --paths --eval "$E" --save_spans "$@"
    run_fold random_ce        "$s" "$k" --train_views segment,random_boundary --paths --eval "$E" --save_spans "$@"
  done; done
  exit
fi
if [ "${RUNS:-main}" = cv ]; then
  for s in $SEEDS; do for k in 0 1 2 3 4; do
    run_fold baseline_segment   "$s" "$k" --train_views segment "$@"
    run_fold augment            "$s" "$k" --train_views segment,word --sample_one "$@"
    run_fold random_consensus   "$s" "$k" --train_views segment,random_boundary --lam "$LAM" "$@"
    run_fold boundary_consensus "$s" "$k" --train_views segment,boundary --lam "$LAM" "$@"
  done; done
  exit
fi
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
