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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.metric import decode, doc_counts, scores  # noqa: E402
from kie.paths import best_path  # noqa: E402
from kie.semi import allowed_labels  # noqa: E402
from scripts.pseudo_labels import CUTS, DROPS, PROBES, VIEWS, boundary, types  # noqa: E402


def marginal_views(prob):
    """The engine's boxes and every random recut that was saved."""
    out = [prob("v3", 0, VIEWS[0])]
    while True:
        try:
            out.append(prob("v3", 0, ("ocr_cut", len(out) - 1)))
        except KeyError:
            return out


def marginal_labels(views, table):
    """Labels decoded from the mean probability over the groupings, not from one of them."""
    logp = torch.from_numpy(np.log(np.mean(views, 0) + 1e-9)).double()
    return np.array(best_path(logp, [False] * len(logp), torch.from_numpy(table).double()[None]))


def votes(name, prob, models, seeds):
    """The predictions behind one check. prob(model, seed, view) gives (words, labels)."""
    return {"confidence": lambda: [prob("v3", 0, VIEWS[0])],
            "engines": lambda: [prob("v3", 0, v) for v in VIEWS],
            "recuts": lambda: [prob("v3", 0, v) for v in CUTS],
            "marginal": lambda: marginal_views(prob),
            "probes": lambda: [prob("v3", 0, v) for v in PROBES],
            "dropout": lambda: [prob("v3", 0, v) for v in DROPS],
            "seeds": lambda: [prob("v3", s, VIEWS[0]) for s in seeds],
            "models": lambda: [prob(m, 0, VIEWS[0]) for m in models],
            "both": lambda: [prob(m, 0, v) for m in models for v in VIEWS]}[name]()


def check_scores(y, names, for_boundary, for_type):
    """Scores of the teacher's labels y: (boundary, type) per entity, and "outside" per word labelled O."""
    kinds = [x[2:] for x in names[1::2]]
    spans = [(np.mean([boundary(p, a, b) for p in for_boundary]), np.mean([types(p, a, b)[kinds.index(k)] for p in for_type]))
             for k, a, b in decode([names[i] for i in y])]
    return spans, np.mean([p[:, 0] for p in for_boundary], 0)[np.asarray(y) == 0]


def seen_sets(paths, names):
    """Every label a word gets in one of the passes. No threshold: a word that never changes has one label."""
    out = np.zeros((len(paths[0]), len(names)), dtype=bool)
    for y in paths:
        out[np.arange(len(y)), y] = True
    return out


def word_sets(y, names, for_boundary, for_type, min_boundary, min_type, min_outside=None, min_whole=None):
    """Allowed labels (words, labels) from the teacher's labels y. With min_whole an entity is
    kept or dropped as a whole, by the product of its two scores."""
    min_outside = min_boundary if min_outside is None else min_outside
    n, kinds = len(names), [x[2:] for x in names[1::2]]
    out = np.ones((len(y), n), dtype=bool)
    outside = np.mean([p[:, 0] for p in for_boundary], 0)
    out[(np.asarray(y) == 0) & (outside >= min_outside)] = allowed_labels("O", None, n)
    for k, a, b in decode([names[i] for i in y]):
        k = kinds.index(k)
        where, what = np.mean([boundary(p, a, b) for p in for_boundary]), np.mean([types(p, a, b)[k] for p in for_type])
        sure, typed = where >= min_boundary, what >= min_type
        if min_whole is not None:
            sure = typed = where * what >= min_whole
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
    ap.add_argument("--keep", type=float, default=0.7, help="share of boundaries, of types and of outside words that is kept")
    ap.add_argument("--label", default="single", choices=("single", "chain", "marginal"),
                    help="labels from the engine's boxes, the same decoded over words, or decoded from the mean over all saved recuts")
    ap.add_argument("--whole", action="store_true", help="keep or drop whole entities instead of boundary and type apart")
    ap.add_argument("--seen", action="store_true", help="allow the labels seen in the passes of --boundary (recuts, probes, dropout)")
    ap.add_argument("--view", default="ocr", help="view of the single pass")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folds = defaultdict(lambda: defaultdict(dict))
    for m in ("v3", "lilt", "layoutlm"):
        for f in sorted(Path(a.root).glob(f"{m}_{a.frac}/seed*_fold*/unlabelled.npz")):
            seed, fold = f.parts[-2].split("_fold")
            z = dict(np.load(f))
            if a.view != "ocr":  # the single pass is read under the name of the engine's boxes
                z.update({k.replace(f"{a.view}|", "ocr|", 1): x for k, x in z.items() if f"{a.view}|" in k})
            folds[fold][m][int(seed[4:])] = z
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pages, soft = [], {}
    for fold, z in folds.items():
        t = z["v3"][0]
        names = [str(x) for x in t["labels"]]
        for uid in [k[: -len("|gold")] for k in t if k.endswith("|gold")]:
            prob = lambda m, s, v: np.exp(z[m][s][f"{uid}|{v[0]}|{v[1]}|p"])
            get = lambda name: votes(name, prob, sorted(z), sorted(z["v3"]))
            passes = {"recuts": CUTS, "probes": PROBES, "dropout": DROPS}.get(a.boundary, VIEWS[:1])
            seen = seen_sets([t[f"{uid}|{v[0]}|{v[1]}|y"] for v in passes], names) if a.seen else None
            y = t[f"{uid}|ocr|0|y"]
            soft[fold, uid] = get("marginal" if a.label == "marginal" else "confidence")
            if a.label != "single":
                y = marginal_labels(get("marginal" if a.label == "marginal" else "confidence"), t["ocr|table"])
            pages.append((fold, uid, t[f"{uid}|gold"], seen, (y, names, get(a.boundary), get(a.type))))
    # the cut is a rank, so that every rule keeps the same amount: averaged votes are less confident
    found = [check_scores(*args) for *_, args in pages]
    spans, cut = np.array([x for f in found for x in f[0]]), lambda v: np.quantile(v, 1 - a.keep) if len(v) else 0.0
    cuts = (cut(spans[:, 0]), cut(spans[:, 1]), cut(np.concatenate([f[1] for f in found])), cut(spans.prod(1)) if a.whole else None)
    mean = {uid: np.mean(views, 0).astype("float32") for uid, views in soft.items()}
    sets, limited, one, right, words = defaultdict(dict), 0, 0, 0, 0
    for fold, uid, gold, seen, args in pages:
        s = sets[fold][uid] = seen if a.seen else word_sets(*args, *cuts)
        some = ~s.all(1)
        sets[fold][uid + "|y"] = np.asarray(args[0], "int8")  # the teacher's labels, for the bands of kie/swap.py
        sets[fold][uid + "|q"] = mean[fold, uid]  # for --soft
        words, limited, one = words + len(s), limited + some.sum(), one + (s.sum(1) == 1).sum()
        right += s[np.arange(len(s)), gold][some].sum()
    for fold, by_page in sets.items():
        np.savez_compressed(Path(a.out) / f"fold{fold}.npz", **by_page)
    spans_of = lambda y, names: set(decode([names[i] for i in y]))
    f1 = scores([doc_counts(spans_of(args[0], args[1]), spans_of(gold, args[1])) for _, _, gold, _, args in pages])
    print(f"{a.label} labels: F1 {f1['f1']:.2f}, precision {f1['precision']:.2f}, recall {f1['recall']:.2f}")
    print(f"{a.boundary}/{a.type}{' whole' if a.whole else ' seen' if a.seen else ''}: {100 * limited / words:.1f}% of words limited, {100 * one / words:.1f}% to one label, "
          f"gold inside the set for {100 * right / max(limited, 1):.1f}%")


if __name__ == "__main__":
    main()
