"""What the remaining errors are, and how much F1 each kind costs.

Usage: python scripts/error_report.py RUN_DIR [--view segment]
RUN_DIR holds one or more folders with spans.json (kie.train --save_spans).
For each kind of error, "fixed F1" is the score if only that kind were repaired.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

KINDS = ("type", "split", "merged", "overlap", "missed")


def kind_of(gold, pred):
    """Kind of error for one gold entity that has no exact match."""
    t, a, b = gold
    hits = [p for p in pred if p[1] < b and p[2] > a]
    if any(p[1] == a and p[2] == b for p in hits):
        return "type"
    if not hits:
        return "missed"
    if all(a <= p[1] and p[2] <= b for p in hits):
        return "split"
    if any(p[1] <= a and b <= p[2] for p in hits):
        return "merged"
    return "overlap"


def repair(gold, pred, kind):
    """Predictions after repairing every gold entity whose error is of this kind."""
    out = set(pred)
    for g in gold - pred:
        if kind_of(g, pred) == kind:
            out -= {p for p in pred - gold if p[1] < g[2] and p[2] > g[1]}
            out.add(g)
    return out


def f1(pages):
    tp = sum(len(g & p) for g, p in pages)
    return 200 * tp / max(1, sum(len(g) + len(p) for g, p in pages))


def repeated(by_page):
    """Do errors repeat across seeds? by_page: uid -> [(gold, pred), ...], one pair per seed.

    Returns, per kind, [errors made by every seed, gold entities with it in any seed], and
    the type errors where every seed gives the same wrong type.
    """
    out, same = {k: [0, 0] for k in KINDS}, []
    for uid, runs in sorted(by_page.items()):
        for g in sorted(runs[0][0]):
            kinds = [None if g in p else kind_of(g, p) for _, p in runs]
            for k in set(kinds) - {None}:
                out[k][1] += 1
                out[k][0] += all(x == k for x in kinds)
            if set(kinds) == {"type"}:
                wrong = [{q[0] for q in p if q[1:] == g[1:]} for _, p in runs]
                if len(set.union(*wrong)) == 1:
                    same.append((uid, *g, wrong[0].pop()))
    return out, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--view", default="segment")
    ap.add_argument("--cases", type=int, default=0, help="list this many type errors shared by every seed")
    a = ap.parse_args()
    pages, multi, seg, by_page = [], [], [], {}
    for f in sorted(Path(a.root).glob("**/spans.json")):
        d = json.loads(f.read_text())
        as_set = lambda x: {tuple(e) for e in x}
        for page, pred in zip(d["pages"], d["pred"][a.view]):
            pages.append((as_set(page["gold"]), as_set(pred)))
            by_page.setdefault(page["uid"], []).append(pages[-1])
            multi.append(as_set(page["multi"]))
            seg.append(page["seg"])
    if not pages:
        sys.exit("no spans.json found")
    gold = sum(len(g) for g, _ in pages)
    print(f"{len(pages)} pages, {gold} entities, F1 {f1(pages):.2f}")
    one, many, by_type = Counter(), Counter(), Counter()
    for (g, p), m in zip(pages, multi):
        for e in g - p:
            k = kind_of(e, p)
            (many if e in m else one)[k] += 1
            by_type[e[0]] += 1
    n_many = sum(len(m) for m in multi)
    print(f"{'error':9s} {'one segment':>12s} {'several':>8s} {'fixed F1':>9s}")
    for k in KINDS:
        print(f"{k:9s} {one[k]:12d} {many[k]:8d} {f1([(g, repair(g, p, k)) for g, p in pages]):9.2f}")
    print(f"{'total':9s} {sum(one.values()):12d} {sum(many.values()):8d}   of {gold - n_many} and {n_many}")
    spurious = sum(1 for g, p in pages for e in p - g if not any(e[1] < x[2] and e[2] > x[1] for x in g))
    print(f"predictions that touch no entity: {spurious}")
    print("F1 without them: %.2f" % f1([(g, {e for e in p if e in g or any(e[1] < x[2] and e[2] > x[1] for x in g)}) for g, p in pages]))
    print("missed or wrong by type:", dict(by_type), "of", dict(Counter(e[0] for g, _ in pages for e in g)))
    conf = Counter((e[0], q[0]) for g, p in pages for e in g - p for q in p if q[1:] == e[1:])
    print("type confusions (gold, predicted):", dict(conf))
    # Do split pieces and merged groups follow segment edges?
    on_edge = off_edge = 0
    for (g, p), s in zip(pages, seg):
        for t, x, y in g - p:
            if kind_of((t, x, y), p) == "split":
                cuts = {e[1] for e in p if x < e[1] < y} | {e[2] for e in p if x < e[2] < y}
                on_edge += sum(s[c] != s[c - 1] for c in cuts)
                off_edge += sum(s[c] == s[c - 1] for c in cuts)
    print(f"cuts inside split entities: {on_edge} at a segment edge, {off_edge} inside a segment")
    if min(map(len, by_page.values())) > 1:
        rep, same = repeated(by_page)
        print("made by every seed / by any seed:", ", ".join(f"{k} {x}/{y}" for k, (x, y) in rep.items()))
        print(f"every seed gives the same wrong type: {len(same)}")
        for c in same[:a.cases]:
            print("case", *c)


if __name__ == "__main__":
    main()
