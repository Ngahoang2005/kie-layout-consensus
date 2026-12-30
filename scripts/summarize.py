"""Mean and standard deviation over seeds, and a paired bootstrap against controls."""
import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.metric import scores  # noqa: E402


KEYS = ("f1", "cross_segment_recall", "cross_segment_precision", "cross_segment_f1")


def bootstrap(a, b, setting, key="f1", n=2000, seed=0, other=None):
    """95% interval of metric(a) - metric(b), resampling test pages; seeds are pooled.

    `other` is the test setting of b when it differs."""
    seeds = sorted(set(a) & set(b))
    pages = len(a[seeds[0]]["uids"])
    by_page = lambda runs, x: [[c for s in seeds for c in runs[s]["counts"][x][p::pages]] for p in range(pages)]
    pa, pb, rng, diffs = by_page(a, setting), by_page(b, other or setting), random.Random(seed), []
    for _ in range(n):
        idx = [rng.randrange(pages) for _ in range(pages)]
        f = lambda x: scores([c for i in idx for c in x[i]])[key]
        diffs.append(f(pa) - f(pb))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def choose_beta(by_seed, betas=("0", "0.5", "1", "2")):
    """Add "segment|chosen": the link weight of each fold is the best one on the other folds."""
    groups = {}
    for name, r in by_seed.items():
        if "_fold" in name and all(f"segment|{b}" in r["counts"] for b in betas):
            groups.setdefault(name.split("_fold")[0], {})[name] = r["counts"]
    for folds in groups.values():
        if len(folds) > 1:
            for name in folds:
                f = lambda b: scores([c for n, x in folds.items() if n != name for c in x[f"segment|{b}"]])["f1"]
                best = max(betas, key=f)
                print(f"{name}: link weight {best}")
                by_seed[name]["counts"]["segment|chosen"] = folds[name][f"segment|{best}"]


def merge_folds(by_seed):
    """Join seedS_foldK results into one result per seed that covers every page once."""
    out = {}
    for name in sorted(by_seed):
        r, seed = by_seed[name], name.split("_fold")[0]
        if seed not in out:
            out[seed] = {"uids": [], "counts": {s: [] for s in r["counts"]}, "folds": 0}
        out[seed]["uids"] += r["uids"]
        out[seed]["folds"] += 1
        for s, c in r["counts"].items():
            # One block per noise draw: keep pages aligned by joining draw by draw.
            n = len(r["uids"])
            draws = [c[i:i + n] for i in range(0, len(c), n)]
            old = out[seed]["counts"][s]
            out[seed]["counts"][s] = [a + b for a, b in zip(old, draws)] if old else draws
    for r in out.values():
        r["counts"] = {s: [x for d in draws for x in d] for s, draws in r["counts"].items()}
        r["scores"] = {s: scores(c) for s, c in r["counts"].items()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--method", default="consensus")
    a = p.parse_args()
    runs = {}
    for f in sorted(Path(a.root).glob("*/seed*/result.json")):
        runs.setdefault(f.parts[-3], {})[f.parts[-2]] = json.loads(f.read_text())
    if not runs:
        sys.exit("no results found")
    for by_seed in runs.values():
        choose_beta(by_seed)
    runs = {name: merge_folds(by_seed) for name, by_seed in runs.items()}
    pages = {tuple(r["uids"]) for by_seed in runs.values() for r in by_seed.values()}
    if len(pages) > 1:
        sys.exit("runs cover different pages; wait until every fold has finished")
    settings = list(dict.fromkeys(s for by_seed in runs.values() for r in by_seed.values() for s in r["scores"]))
    for key in KEYS:
        print(f"\n{key}, mean ± sd\n| run | seeds | " + " | ".join(settings) + " |\n|" + "---|" * (len(settings) + 2))
        for name, by_seed in runs.items():
            cells = []
            for s in settings:
                x = [r["scores"][s][key] for r in by_seed.values() if s in r["scores"]]
                if not x:
                    cells.append("-")
                    continue
                cells.append(f"{st.mean(x):.2f}" + (f" ± {st.stdev(x):.2f}" if len(x) > 1 else ""))
            print(f"| {name} | {len(by_seed)} | " + " | ".join(cells) + " |")
    if a.method in runs:
        print(f"\n95% interval of {a.method} - control, same setting")
        for name in runs:
            if name != a.method and set(runs[name]) & set(runs[a.method]):
                for s in [s for s in settings if "+" not in s and s != "line" and "|" not in s and not s.endswith(("@word", "@chain"))]:
                    cells = []
                    for key in ("f1", "cross_segment_recall", "cross_segment_f1"):
                        lo, hi = bootstrap(runs[a.method], runs[name], s, key)
                        cells.append(f"{key} [{lo:+.2f}, {hi:+.2f}]")
                    print(f"  vs {name:18s} {s:14s} " + "  ".join(cells))
    for name, by_seed in runs.items():
        for s in [s for s in settings if "@" in s and s in next(iter(by_seed.values()))["scores"]]:
            base = s.split("@")[0]
            for other in [base] + ([base + "@chain"] if s.endswith("@layout") else []):
                lo, hi = bootstrap(by_seed, by_seed, s, other=other)
                print(f"{name} {s} - {other}: f1 [{lo:+.2f}, {hi:+.2f}]")
        for s in [s for s in settings if "|" in s and s in next(iter(by_seed.values()))["scores"]]:
            for ref in runs:  # joint types and links against the plain tagger
                lo, hi = bootstrap(by_seed, runs[ref], s, other="segment")
                print(f"{name} {s} - {ref} segment: f1 [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
