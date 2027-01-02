"""One pass over several groupings against its controls (runs of scripts/pool.sh and scripts/pool_few.sh). Seeds are pooled.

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
            names = ["word" if "word" in n else m.format(v) for v in VIEWS]
            names = [s + "@chain" for s in names]
            have = next(iter(runs[n].values()))["scores"]
            if not any(s in have for s in names):
                continue
            names = [s if s in have else None for s in names]
            rows[n, m] = names
    print(f"\nF1 on {', '.join(VIEWS)}, mean")
    for (n, m), names in rows.items():
        x = [f1(n, s) if s else float("nan") for s in names]
        print(f"{n:15s} {m.format('v'):12s}" + " ".join(f"{v:6.2f}" for v in x) + f" {sum(x) / 4:6.2f}")
    print("\ndifference [95% interval over pages]")

    def compare(a, b):
        if a in rows and b in rows:
            line = []
            for s, t, v in zip(rows[a], rows[b], VIEWS):
                if not s or not t:
                    continue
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
    for f in sorted({n.split("_")[-1] for n in runs if n.startswith("soft_pool_")}):
        pool, views, cuts = f"soft_pool_{f}", f"soft_views_{f}", f"soft_cuts_{f}"
        for other in ((views, "{}"), (cuts, "{}"), (f"soft_word_{f}", "{}"), (f"soft_pair_{f}", "pair_{}"), (f"views_{f}", "{}"),
                      (views, "pool20_{}"), (cuts, "pool20_{}"), (views, "{}:cut20"), (cuts, "{}:cut20")):
            compare((pool, "pool8_{}"), other)
        for n in (f"views_{f}", views, cuts):
            compare((n, "pool20_{}"), (n, "{}"))
            compare((n, "pool20_{}"), (f"soft_word_{f}", "{}"))
    for f in sorted({n.split("_")[-1] for n in runs if n.startswith("avg_")}):  # scripts/teach.sh
        for m in ("{}", "pool20_{}"):
            for a, b in (("avg", "one"), ("avg2", "avg"), ("avg", "views"), ("one", "views")):
                compare((f"{a}_{f}", m), (f"{b}_{f}", m))
        for a, b in (("avg", "word1"), ("avg2", "word2")):
            compare((f"{a}_{f}", "pool20_{}"), (f"{b}_{f}", "{}"))
        for a, b in (("word1", "word0"), ("word2", "word1")):
            compare((f"{a}_{f}", "{}"), (f"{b}_{f}", "{}"))


if __name__ == "__main__":
    main()
