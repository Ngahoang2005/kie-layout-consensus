"""Which perturbation finds wrong pseudo labels? A fair test for dropout, and the ceiling of any filter.

Usage: python scripts/filters.py ROOT --frac 0.25 --ocr ocr/tesseract_lines.json
ROOT holds v3_FRAC with unlabelled.npz from
  --unlabelled_eval ocr,ocr_cut,ocr_drop,ocr_drop20,ocr_drop30 --noise_draws 19

1. Every perturbation with 4, 8 and 20 passes (the plain pass counts as one) and two scores: the
   mean probability of the entity, and the share of passes that predict exactly this entity.
2. At equal rejection rates, how many confident errors each perturbation catches, for entities
   whose two borders both fall on a box edge and for the others.
3. A logistic mix of all scores, fitted on other pages with gold labels: an optimistic ceiling.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.metric import decode  # noqa: E402
from scripts.agreement import aurc  # noqa: E402
from scripts.pseudo_labels import boundary, types  # noqa: E402

KINDS = ("ocr_cut", "ocr_drop", "ocr_drop20", "ocr_drop30")


def logistic(x, y, steps=30, ridge=1.0):
    """Weights of a ridge logistic regression by Newton's method; x has a column of ones."""
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w)), x.T @ (y - p) - ridge * w)
    return w


def mix(x, y, page, folds=5):
    """Scores of a logistic mix, each page scored by a model fitted on other pages."""
    x = (x - x.mean(0)) / (x.std(0) + 1e-9)
    x, pages, out = np.c_[x, np.ones(len(x))], np.unique(page), np.zeros(len(y))
    part = dict(zip(np.random.default_rng(0).permutation(pages), np.arange(len(pages)) % folds))
    part = np.array([part[p] for p in page])
    for k in range(folds):
        out[part == k] = x[part == k] @ logistic(x[part != k], y[part != k].astype(float))
    return out


def rows_of(path, boxes, passes):
    z = dict(np.load(path))
    names = [str(x) for x in z["labels"]]
    kinds = [x[2:] for x in names[1::2]]
    spans = lambda y: decode([names[i] for i in y])
    for uid in sorted(k[:-5] for k in z if k.endswith("|gold")):
        gold, b = set(spans(z[f"{uid}|gold"])), boxes[uid]
        edge = lambda i: i in (0, len(b)) or b[i - 1] != b[i]
        n = {k: sum(f"{uid}|{k}|{d}|p" in z for d in range(max(passes) - 1)) for k in KINDS}
        views = {k: [(np.exp(z[f"{uid}|{v}|{d}|p"]), set(spans(z[f"{uid}|{v}|{d}|y"])))
                     for v, d in [("ocr", 0)] + [(k, d) for d in range(n[k])]] for k in KINDS if n[k]}
        for k, i, j in sorted(spans(z[f"{uid}|ocr|0|y"]), key=lambda e: e[1]):
            at, s = kinds.index(k), {}
            one = lambda p: boundary(p, i, j) * types(p, i, j)[at]
            for name, runs in views.items():
                each, same = np.array([one(p) for p, _ in runs]), np.array([(k, i, j) in y for _, y in runs])
                s["confidence"] = each[0]
                for m in passes:
                    if m <= len(runs):
                        s[f"{name} x{m} mean"] = each[:m].mean()
                        s[f"{name} x{m} same"] = same[:m].mean() + 1e-3 * each[0]  # ties by confidence
            yield uid, (k, i, j) in gold, edge(i) and edge(j), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--frac", default="0.25")
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    boxes, rows = json.loads(Path(a.ocr).read_text()), []
    for f in sorted(Path(a.root).glob(f"v3_{a.frac}/seed*_fold*/unlabelled.npz")):
        rows += rows_of(f, boxes, (4, 8, 20))
    page, right, edge = (np.array([r[i] for r in rows]) for i in range(3))
    s = {k: np.array([r[3][k] for r in rows]) for k in rows[0][3]}
    s["mix of all"] = mix(np.stack(list(s.values()), 1), right, page)
    where = [np.flatnonzero(page == u) for u in np.unique(page)]
    draws = [np.concatenate([where[k] for k in np.random.default_rng(b).integers(len(where), size=len(where))]) for b in range(a.boot)]
    ref = "ocr_cut x4 mean"
    base = np.array([aurc(s[ref][i], right[i]) for i in draws])
    print(f"{len(rows)} entities, {100 * right.mean():.1f}% right. AURC, and 95% page interval of the difference to {ref}")
    for k, v in s.items():
        d = np.array([aurc(v[i], right[i]) for i in draws]) - base
        print(f"  {k:22s} {aurc(v, right):6.2f}  [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
    sure = s["confidence"] >= np.median(s["confidence"])
    print(f"errors among the more confident half: {(sure & ~right & edge).sum()} with both borders on a box edge, {(sure & ~right & ~edge).sum()} others")
    for k in [k for k in s if " x4 " in k or k == "confidence"]:
        cells = []
        for q in (0.1, 0.2, 0.3):
            out = np.zeros(len(right), bool)
            pick = np.flatnonzero(sure)
            out[pick[np.argsort(s[k][pick], kind="stable")[: int(q * len(pick))]]] = True
            share = lambda m: 100 * (out & ~right & m).sum() / max((sure & ~right & m).sum(), 1)
            cells.append(f"{share(edge):5.1f} {share(~edge):5.1f}")
        print(f"  {k:22s} caught (on edge, other) when rejecting 10%, 20%, 30%: " + " | ".join(cells))


if __name__ == "__main__":
    main()
