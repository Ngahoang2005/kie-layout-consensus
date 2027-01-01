"""Rules for the cuts against random cuts, same model and same number of passes (runs of scripts/guided.sh)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize import bootstrap, merge_folds  # noqa: E402

VIEWS = ("segment", "word", "ocr", "paddle")


def main():
    runs = {}
    for root in sys.argv[1:]:
        for f in sorted(Path(root).glob("*/seed*/result.json")):
            runs.setdefault(f.parts[-3], {})[f.parts[-2]] = json.loads(f.read_text())
    for name, run in runs.items():
        run = merge_folds(run)
        f1 = lambda s: sum(r["scores"][s]["f1"] for r in run.values()) / len(run)
        print(f"\n{name}: F1 {', '.join(VIEWS)}, mean | minus random cuts, same passes")
        for k in (1, 3, 5, 20):
            for kind in ("cut", "sure", "post", "unsure", "against") if k > 1 else ("cut",):
                x = [f1(f"{v}:{kind}{k}@chain") for v in VIEWS]
                line = f"{kind + str(k):10s}" + " ".join(f"{v:6.2f}" for v in x) + f" {sum(x) / 4:6.2f}"
                if kind != "cut":
                    for v in VIEWS:
                        a, b = f"{v}:{kind}{k}@chain", f"{v}:cut{k}@chain"
                        lo, hi = bootstrap(run, run, a, other=b, n=500)
                        line += f" | {f1(a) - f1(b):+.2f} [{lo:+.2f}, {hi:+.2f}]"
                print(line)


if __name__ == "__main__":
    main()
