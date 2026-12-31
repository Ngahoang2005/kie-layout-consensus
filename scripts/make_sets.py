"""Write the label sets for kie.train --semi pseudo.

Usage: python scripts/make_sets.py ROOT --frac 0.25 --boundary engines --type models --out ROOT/sets
ROOT is as for scripts/pseudo_labels.py. The teacher proposes entities on the pages without labels.
The votes named by --boundary and --type decide separately whether the boundary and the type are
kept. A word outside every entity becomes O when the boundary votes agree on it. Everything else
stays open. Gold labels are used only for the printed precision. Writes OUT/fold<k>.npz.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.metric import decode  # noqa: E402
from kie.semi import allowed_labels  # noqa: E402
from scripts.pseudo_labels import CUTS, VIEWS, boundary, types  # noqa: E402


def votes(name, prob, models, seeds):
    """The predictions behind one check. prob(model, seed, view) gives (words, labels)."""
    return {"confidence": lambda: [prob("v3", 0, VIEWS[0])],
            "engines": lambda: [prob("v3", 0, v) for v in VIEWS],
            "recuts": lambda: [prob("v3", 0, v) for v in CUTS],
            "seeds": lambda: [prob("v3", s, VIEWS[0]) for s in seeds],
            "models": lambda: [prob(m, 0, VIEWS[0]) for m in models],
            "both": lambda: [prob(m, 0, v) for m in models for v in VIEWS]}[name]()


def word_sets(y, names, for_boundary, for_type, min_boundary, min_type):
    """Allowed labels (words, labels) from the teacher's labels y."""
    n, kinds = len(names), [x[2:] for x in names[1::2]]
    out = np.ones((len(y), n), dtype=bool)
    outside = np.mean([p[:, 0] for p in for_boundary], 0)
    out[(np.asarray(y) == 0) & (outside >= min_boundary)] = allowed_labels("O", None, n)
    for k, a, b in decode([names[i] for i in y]):
        k = kinds.index(k)
        sure = np.mean([boundary(p, a, b) for p in for_boundary]) >= min_boundary
        typed = np.mean([types(p, a, b)[k] for p in for_type]) >= min_type
        for i in range(a, b):
            if sure or typed:
                out[i] = allowed_labels(None if not sure else "B" if i == a else "I", k if typed else None, n)
            if typed and not sure:
                out[i, 0] = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--frac", default="0.25")
    ap.add_argument("--boundary", default="engines")
    ap.add_argument("--type", default="models")
    ap.add_argument("--min_boundary", type=float, default=0.8)
    ap.add_argument("--min_type", type=float, default=0.9)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folds = defaultdict(lambda: defaultdict(dict))
    for m in ("v3", "lilt", "layoutlm"):
        for f in sorted(Path(a.root).glob(f"{m}_{a.frac}/seed*_fold*/unlabelled.npz")):
            seed, fold = f.parts[-2].split("_fold")
            folds[fold][m][int(seed[4:])] = dict(np.load(f))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    limited = one = right = words = 0
    for fold, z in folds.items():
        t = z["v3"][0]
        names, sets = [str(x) for x in t["labels"]], {}
        for uid in [k[: -len("|gold")] for k in t if k.endswith("|gold")]:
            prob = lambda m, s, v: np.exp(z[m][s][f"{uid}|{v[0]}|{v[1]}|p"])
            get = lambda name: votes(name, prob, sorted(z), sorted(z["v3"]))
            s = sets[uid] = word_sets(t[f"{uid}|ocr|0|y"], names, get(a.boundary), get(a.type), a.min_boundary, a.min_type)
            some = ~s.all(1)
            words, limited, one = words + len(s), limited + some.sum(), one + (s.sum(1) == 1).sum()
            right += s[np.arange(len(s)), t[f"{uid}|gold"]][some].sum()
        np.savez_compressed(Path(a.out) / f"fold{fold}.npz", **sets)
    print(f"{a.boundary}/{a.type}: {100 * limited / words:.1f}% of words limited, {100 * one / words:.1f}% to one label, "
          f"gold inside the set for {100 * right / max(limited, 1):.1f}%")


if __name__ == "__main__":
    main()
