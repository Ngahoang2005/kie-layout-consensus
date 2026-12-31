"""Does agreement between OCR engines tell which extracted entities are wrong?

Usage: python scripts/agreement.py ROOT   (runs of RUNS=agree scripts/run_ablation.sh)

A  A confidence threshold is tuned on one engine and used on another. Risk of a page is
   (accepted and wrong) / (predicted); the threshold is the loosest one that conformal risk
   control allows at level alpha. Reported: risk on the other engine minus risk on the same one.
B  Area under the risk-coverage curve (AURC, lower is better) of four scores for the entities
   predicted from one engine: confidence alone, plus agreement with the other two engines, plus
   agreement with two random recuts of the same engine (as many passes), plus word boxes.
C  The control: a model trained with word boxes (run word_ce) reads each engine's boxes word by word,
   in one pass. Same risk table as A, and its AURC against "+ engines" of every run.
   Scores are logistic regressions fitted on other pages. 95% intervals resample pages.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.metric import decode  # noqa: E402

ENGINES = ("ocr", "paddle", "doctr")


def fit_logistic(x, y, l2=1.0, steps=30):
    """Newton's method with a ridge on standardised features. Returns a scoring function."""
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = lambda x: np.c_[(x - mu) / sd, np.ones(len(x))]
    X, w = z(x), np.zeros(x.shape[1] + 1)
    ridge = np.diag([l2] * x.shape[1] + [1e-6])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + ridge, X.T @ (p - y) + ridge @ w)
    return lambda x: z(x) @ w


def aurc(score, right):
    """Mean error rate over all coverages, ties in random but fixed order."""
    order = np.lexsort((np.random.default_rng(0).random(len(score)), -score))
    return 100 * np.mean(np.cumsum(~right[order]) / np.arange(1, len(score) + 1))


def threshold(score, wrong, page, alpha):
    """Loosest threshold with (n * risk + 1) / (n + 1) <= alpha; risk is the mean over pages."""
    pages, idx = np.unique(page, return_inverse=True)
    size, order = np.bincount(idx), np.argsort(-score)
    risk = np.cumsum((wrong / size[idx])[order])  # sum over pages, grows as more is accepted
    ok = np.flatnonzero(risk + 1 <= alpha * (len(pages) + 1))
    return np.inf if len(ok) == 0 else score[order][ok[-1]]


def page_risk(score, wrong, page, t):
    _, idx = np.unique(page, return_inverse=True)
    return (np.bincount(idx, wrong * (score >= t)) / np.bincount(idx)).mean()


def features(z, uid, names, main, witnesses):
    """Entities found from `main`: confidence, votes and pooled confidence of each witness group."""
    p, y = z[f"{uid}|{main}|0|p"], z[f"{uid}|{main}|0|y"]
    gold = decode([names[k] for k in z[f"{uid}|gold"]])
    found = sorted(decode([names[k] for k in y]), key=lambda e: e[1])
    logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(q, 1e-6, 1 - 1e-6))
    rows = []
    for t, a, b in found:
        idx, lab = np.arange(a, b), y[a:b]
        row = [logit(np.exp(p[idx, lab]).min())]
        for group in witnesses:
            votes = [(t, a, b) in seen for _, seen in group]
            pooled = np.mean([np.exp(q[idx, lab]) for q, _ in group], 0).min()
            row += [np.mean(votes), logit(pooled)]
        rows.append(row + [(t, a, b) in gold])
    return rows


def load(folder):
    """{engine: (features, right, page)} pooled over the folds of one seed."""
    out = {e: ([], [], []) for e in ENGINES}
    for f in folder:
        z = dict(np.load(f))
        names = [str(x) for x in z.pop("labels")]
        seen = lambda uid, v, d: (z[f"{uid}|{v}|{d}|p"], decode([names[k] for k in z[f"{uid}|{v}|{d}|y"]]))
        for uid in sorted(k.split("|")[0] for k in z if k.endswith("|gold")):
            for e in ENGINES:
                other = [seen(uid, v, 0) for v in ENGINES if v != e]
                cuts = [seen(uid, f"{e}_cut", d) for d in (0, 1)]
                rows = features(z, uid, names, e, [other, cuts, [seen(uid, "word", 0)]])
                out[e][0].extend(r[:-1] for r in rows)
                out[e][1].extend(r[-1] for r in rows)
                out[e][2].extend([uid] * len(rows))
    return {e: tuple(np.array(x) for x in v) for e, v in out.items()}


SCORES = {"confidence": [0], "+ engines": [0, 1, 2], "+ recuts": [0, 3, 4], "+ word boxes": [0, 5, 6]}


def cross_fit(x, right, page, cols, k=5):
    pages = np.unique(page)
    part = dict(zip(pages, np.random.default_rng(1).permutation(len(pages)) % k))
    part, out = np.array([part[u] for u in page]), np.zeros(len(x))
    for i in range(k):
        out[part == i] = fit_logistic(x[part != i][:, cols], right[part != i].astype(float))(x[part == i][:, cols])
    return out


def load_words(folder):
    """The control's own entities: confidence only, from the engine boxes taken word by word."""
    out = {e: ([], [], []) for e in ENGINES}
    for f in folder:
        z = dict(np.load(f))
        names = [str(x) for x in z.pop("labels")]
        for uid in sorted(k.split("|")[0] for k in z if k.endswith("|gold")):
            for e in ENGINES:
                if f"{uid}|{e}_word|0|p" in z:
                    rows = features(z, uid, names, f"{e}_word", [])
                    out[e][0].extend(r[:-1] for r in rows)
                    out[e][1].extend(r[-1] for r in rows)
                    out[e][2].extend([uid] * len(rows))
    return {e: tuple(np.array(x) for x in v) for e, v in out.items()}


def risk_table(data, splits):
    for alpha in (0.05, 0.10):
        print(f"  alpha {alpha:.0%}: risk on the tested engine (change from the tuned one, coverage)")
        for tune in ENGINES:
            cells = []
            for test in ENGINES:
                risk, cover, diff = [], [], []
                for d in data.values():
                    pages = np.unique(d[tune][2])
                    for r in range(splits):
                        half = set(np.random.default_rng(r).permutation(pages)[: len(pages) // 2])
                        x, right, page = d[tune]
                        m = np.array([u in half for u in page])
                        t = threshold(x[m, 0], ~right[m], page[m], alpha)
                        same = page_risk(x[~m, 0], ~right[~m], page[~m], t)
                        x, right, page = d[test]
                        m = np.array([u in half for u in page])
                        risk.append(page_risk(x[~m, 0], ~right[~m], page[~m], t))
                        diff.append(risk[-1] - same)
                        cover.append((x[~m, 0] >= t).mean())
                cells.append(f"{test} {100 * np.mean(risk):.1f} ({100 * np.mean(diff):+.1f}, cov {100 * np.mean(cover):.0f})")
            print(f"  tuned on {tune:7s} " + "  ".join(cells))


def seeds_of(run):
    seeds = defaultdict(list)
    for f in sorted(run.glob("seed*/probs.npz")):
        seeds[f.parts[-2].split("_")[0]].append(f)
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    words = Path(a.root) / "word_ce"
    control = {s: load_words(fs) for s, fs in seeds_of(words).items()} if words.is_dir() else {}
    control = {s: d for s, d in control.items() if all(len(v[0]) for v in d.values())}
    if control:
        f1 = {e: np.mean([d[e][1].mean() for d in control.values()]) for e in ENGINES}
        print("C, precision " + ", ".join(f"{e} {100 * v:.1f}" for e, v in f1.items()))
        risk_table(control, a.splits)
    for run in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        data = {s: load(fs) for s, fs in seeds_of(run).items()}
        if not data:
            continue
        print(f"\n== {run.name}, {len(data)} seeds")
        print("A")
        risk_table(data, a.splits)
        total = defaultdict(list)
        print("B AURC, lower is better")
        for e in ENGINES:
            pts, boots = defaultdict(list), defaultdict(list)
            for seed, d in data.items():
                x, right, page = d[e]
                s = {n: cross_fit(x, right, page, c) for n, c in SCORES.items()}
                where = [np.flatnonzero(page == u) for u in np.unique(page)]
                for n in SCORES:
                    pts[n].append(aurc(s[n], right))
                for b in range(a.boot):
                    i = np.concatenate([where[k] for k in np.random.default_rng(b).integers(len(where), size=len(where))])
                    for n in SCORES:
                        boots[n, b].append(aurc(s[n][i], right[i]))
                if seed in control:
                    cx, cr, cp = control[seed][e]
                    here = [np.flatnonzero(cp == u) for u in np.unique(page)]
                    pts["control C"].append(aurc(cx[:, 0], cr))
                    for b in range(a.boot):
                        i = np.concatenate([here[k] for k in np.random.default_rng(b).integers(len(here), size=len(here))])
                        boots["control C", b].append(aurc(cx[i, 0], cr[i]))
            print(f"  {e:7s} error {100 * (1 - np.mean([d[e][1].mean() for d in data.values()])):.1f}%  "
                  + "  ".join(f"{n} {np.mean(v):.2f}" for n, v in pts.items()))
            for n, m in (("+ engines", "confidence"), ("+ engines", "+ recuts"), ("+ engines", "+ word boxes"), ("+ recuts", "confidence"),
                         ("+ engines", "control C")):
                if m not in pts or len(pts[m]) != len(pts[n]):
                    continue
                diff = [np.mean(boots[n, b]) - np.mean(boots[m, b]) for b in range(a.boot)]
                total[n, m].append(diff)
                print(f"    {n} vs {m}: [{np.percentile(diff, 2.5):+.2f}, {np.percentile(diff, 97.5):+.2f}]")
        for (n, m), v in total.items():  # the same pages are drawn for every engine
            diff = np.mean(v, 0)
            print(f"  all engines, {n} vs {m}: {diff.mean():+.2f} [{np.percentile(diff, 2.5):+.2f}, {np.percentile(diff, 97.5):+.2f}]")


if __name__ == "__main__":
    main()
