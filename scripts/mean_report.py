"""Averaging over box groupings against one pass and against dropout (runs of scripts/mean.sh).

Usage: python scripts/mean_report.py ROOT [ROOT ...]   ROOT holds RUN/seedS_foldK/result.json; seeds are pooled
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize import bootstrap, merge_folds  # noqa: E402

VIEWS = ("segment", "word", "ocr", "paddle")
MODES = os.environ.get("MODES", "cut1,cut5,cut20,drop5,drop20").split(",")


def main():
    runs = {}
    for root in sys.argv[1:]:
        for f in sorted(Path(root).glob("*/seed*/result.json")):
            runs.setdefault(f.parts[-3], {})[f.parts[-2]] = json.loads(f.read_text())
    runs = {n: merge_folds(r) for n, r in runs.items()}
    f1 = lambda run, s: sum(r["scores"][s]["f1"] for r in run.values()) / len(run)
    diff = lambda a, b, s, t: "{:+.2f} [{:+.2f}, {:+.2f}]".format(f1(runs[a], s) - f1(runs[b], t), *bootstrap(runs[a], runs[b], s, other=t, n=1000))
    print(f"\npooled F1: {', '.join(VIEWS)}, mean")
    for n, run in runs.items():
        for m in MODES:
            x = [f1(run, f"{v}:{m}@chain") for v in VIEWS]
            print(f"{n:14s} {m:7s}" + " ".join(f"{v:6.2f}" for v in x) + f"  {sum(x) / 4:6.2f}")
    last = MODES[-1]
    print(f"\nsame model, 20 groupings minus one pass | minus {last}")
    for n in runs:
        for v in VIEWS:
            s = f"{v}:cut20@chain"
            print(f"{n:14s} {v:8s} {diff(n, n, s, f'{v}:cut1@chain')} | {diff(n, n, s, f'{v}:{last}@chain')}")
    for a, b in (("soft", "marginal"), ("marginal", "recuts"), ("recuts", "confidence"), ("recuts", "labelled_only"), ("full", "recuts"),
                 ("cuts_1", "plain_1"), ("cuts_1", "views_1"), ("cuts_0.25", "plain_0.25"), ("cuts_0.25", "views_0.25")):
        if a in runs and b in runs:
            for m in ("cut1", "cut20"):
                print(f"{a} - {b}, {m}: " + "  ".join(f"{v} {diff(a, b, *[f'{v}:{m}@chain'] * 2)}" for v in VIEWS))


if __name__ == "__main__":
    main()
