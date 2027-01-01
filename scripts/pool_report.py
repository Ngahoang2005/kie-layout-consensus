"""One pass over several groupings against its controls (runs of scripts/pool.sh). Seeds are pooled.

Usage: python scripts/pool_report.py ROOT [ROOT ...]
"""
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
    runs = {n: merge_folds(r) for n, r in runs.items()}
    f1 = lambda n, s: sum(r["scores"][s]["f1"] for r in runs[n].values()) / len(runs[n])
    rows = {}
    for n in runs:
        modes = {"word": ["{}"], "pair": ["pair_{}"], "pool": ["pool8_{}"]}.get(n.split("_")[1 if n.startswith("soft") else 0], ["{}", "pool20_{}", "{}:cut3", "{}:cut5", "{}:cut20", "{}:best20"]
                 + [f"{{}}:{kind}{k}" for k in (3, 5, 20) for kind in ("sure", "post", "unsure", "against")])
        for m in modes:
            names = [m.format(v) + "@chain" for v in VIEWS] if not n.endswith("word") and n != "word_1" else ["word@chain"] * 4
            if all(s in next(iter(runs[n].values()))["scores"] for s in names):
                rows[n, m] = names
    print(f"\nF1 on {', '.join(VIEWS)}, mean")
    for (n, m), names in rows.items():
        x = [f1(n, s) for s in names]
        print(f"{n:10s} {m.format('v'):12s}" + " ".join(f"{v:6.2f}" for v in x) + f" {sum(x) / 4:6.2f}")
    print("\ndifference [95% interval over pages]")

    def compare(a, b):
        if a in rows and b in rows:
            line = []
            for s, t, v in zip(rows[a], rows[b], VIEWS):
                lo, hi = bootstrap(runs[a[0]], runs[b[0]], s, other=t, n=1000)
                line.append(f"{v} {f1(a[0], s) - f1(b[0], t):+.2f} [{lo:+.2f}, {hi:+.2f}]")
            print(f"{a[0]} {a[1].format('v')} - {b[0]} {b[1].format('v')}: " + "  ".join(line))

    for pool, pair, word, cuts in (("pool_1", "pair_1", "word_1", "cuts_1"), ("soft_pool", "soft_pair", "soft_word", "soft_cuts")):
        for other in ((cuts, "{}"), (pair, "pair_{}"), (word, "{}"), (cuts, "{}:cut20")):
            compare((pool, "pool8_{}"), other)
        compare((cuts, "{}:cut20"), (word, "{}"))
        compare((cuts, "{}:cut20"), (cuts, "{}"))
    compare(("cuts_1", "pool20_{}"), ("cuts_1", "{}"))
    for k in (3, 5):
        for kind in ("sure", "post", "unsure", "against"):
            compare(("cuts_1", f"{{}}:{kind}{k}"), ("cuts_1", f"{{}}:cut{k}"))


if __name__ == "__main__":
    main()
