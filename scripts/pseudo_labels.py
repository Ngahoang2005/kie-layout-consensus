"""How good are pseudo labels, and which check picks the good ones?

Usage: python scripts/pseudo_labels.py ROOT --frac 0.25   (runs of RUNS=few scripts/run_ablation.sh)
ROOT holds v3_FRAC, lilt_FRAC and layoutlm_FRAC. The teacher is v3 seed 0 on Tesseract boxes.

Entity candidates come from the teacher on the pages without labels. Two questions are asked
separately: is the boundary right, and, where it is, is the type right? Each check ranks the
candidates; reported are the precision of the best 50% and 80%, and the area under the
risk-coverage curve (AURC, lower is better) with 95% page intervals of the difference.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.metric import decode  # noqa: E402
from scripts.agreement import aurc  # noqa: E402

VIEWS = [("ocr", 0), ("paddle", 0), ("doctr", 0), ("word", 0)]
PROBES = [("ocr", 0), ("ocr_probe", 0), ("ocr_probe", 1), ("ocr_probe", 2)]
DROPS = [("ocr", 0), ("ocr_drop", 0), ("ocr_drop", 1), ("ocr_drop", 2)]
CUTS = [("ocr", 0), ("ocr_cut", 0), ("ocr_cut", 1), ("ocr_cut", 2)]


def boundary(p, a, b):
    """Probability that an entity of any type covers exactly the words a..b-1, from p (words, labels)."""
    begin, inside = p[:, 1::2].sum(1), p[:, 2::2].sum(1)
    return begin[a] * np.prod(inside[a + 1:b]) * (1 - inside[b] if b < len(p) else 1)


def types(p, a, b):
    """Distribution over types for the words a..b-1."""
    logp = np.log(p[a:b, 1::2] + p[a:b, 2::2] + 1e-9).mean(0)
    q = np.exp(logp - logp.max())
    return q / q.sum()


def candidates(files):
    """files: {model: {seed: path}} of one fold. Returns rows (page, boundary right, type right, {check: score})."""
    z = {m: {s: dict(np.load(f)) for s, f in by.items()} for m, by in files.items()}
    t = z["v3"][0]
    names = [str(x) for x in t["labels"]]
    kinds = [x[2:] for x in names[1::2]]
    prob = lambda m, s, uid, v: np.exp(z[m][s][f"{uid}|{v[0]}|{v[1]}|p"])
    rows = []
    for uid in sorted(k.split("|")[0] for k in t if k.endswith("|gold")):
        gold = {(a, b): k for k, a, b in decode([names[i] for i in t[f"{uid}|gold"]])}
        teacher = [prob("v3", 0, uid, v) for v in VIEWS if f"{uid}|{v[0]}|{v[1]}|p" in t]
        groups = {"confidence": teacher[:1], "engines": teacher, "recuts": [prob("v3", 0, uid, v) for v in CUTS],
                  "seeds": [prob("v3", s, uid, v) for s in z["v3"] for v in VIEWS[:1]],
                  "models": [prob(m, 0, uid, VIEWS[0]) for m in z],
                  "models x engines": [prob(m, 0, uid, v) for m in z for v in VIEWS if f"{uid}|{v[0]}|{v[1]}|p" in z[m][0]]}
        for name, views in {"probes": PROBES, "dropout": DROPS}.items():
            if f"{uid}|{views[-1][0]}|2|p" in t:
                groups[name] = [prob("v3", 0, uid, v) for v in views]
        for k, a, b in sorted(decode([names[i] for i in t[f"{uid}|ocr|0|y"]]), key=lambda e: e[1]):
            at = kinds.index(k)
            rows.append((uid, (a, b) in gold, gold.get((a, b)) == k,
                         {g: (np.mean([boundary(p, a, b) for p in ps]), np.mean([types(p, a, b)[at] for p in ps])) for g, ps in groups.items()}))
    return rows


def report(title, page, right, scores, boot):
    if not len(right):
        return print(f"{title}: no candidates")
    print(f"{title}: {len(right)} candidates, {100 * right.mean():.1f}% right")
    where = [np.flatnonzero(page == u) for u in np.unique(page)]
    draws = [np.concatenate([where[k] for k in np.random.default_rng(b).integers(len(where), size=len(where))]) for b in range(boot)]
    base = np.array([aurc(scores["confidence"][i], right[i]) for i in draws])
    for name, s in scores.items():
        order = np.argsort(-s, kind="stable")
        best = lambda q: 100 * right[order[: int(q * len(right))]].mean()
        diff = np.array([aurc(s[i], right[i]) for i in draws]) - base
        print(f"  {name:17s} best 50% {best(.5):5.1f}  best 80% {best(.8):5.1f}  AURC {aurc(s, right):5.2f}"
              + ("" if name == "confidence" else f"  vs confidence [{np.percentile(diff, 2.5):+.2f}, {np.percentile(diff, 97.5):+.2f}]"))
    for name in ("recuts", "dropout"):  # the same number of passes
        if "probes" in scores and name in scores:
            diff = [aurc(scores["probes"][i], right[i]) - aurc(scores[name][i], right[i]) for i in draws]
            print(f"  probes vs {name} [{np.percentile(diff, 2.5):+.2f}, {np.percentile(diff, 97.5):+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--frac", default="0.25")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    folds = defaultdict(lambda: defaultdict(dict))
    for m in ("v3", "lilt", "layoutlm"):
        for f in sorted(Path(a.root).glob(f"{m}_{a.frac}/seed*_fold*/unlabelled.npz")):
            seed, fold = f.parts[-2].split("_fold")
            folds[fold][m][int(seed[4:])] = f
    rows = []
    for k, files in folds.items():  # a page is unlabelled in several folds: each copy is its own page
        rows += [(f"{k}|{u}", *r) for u, *r in candidates(files)]
    page, right, typed = np.array([r[0].split("|")[1] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    print(f"labels kept: {a.frac}")
    col = lambda j, m: {g: np.array([r[3][g][j] for r in rows])[m] for g in rows[0][3]}
    report("boundary", page, right, col(0, slice(None)), a.boot)
    report("type, where the boundary is right", page[right], typed[right], col(1, right), a.boot)
    both = {g: v * col(1, slice(None))[g] for g, v in col(0, slice(None)).items()}
    both["engines for boundary, models for type"] = col(0, slice(None))["engines"] * col(1, slice(None))["models"]
    report("whole entity", page, typed, both, a.boot)


if __name__ == "__main__":
    main()
