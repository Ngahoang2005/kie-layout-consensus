"""How an OCR engine groups words, learned from its output, as a source of training boxes.

An engine reads pages for which we know the word boxes. We count how often it keeps two
neighbours on a line in one box, by the gap between them, how its boxes differ from the
union of their words, and how often it misses text (such words keep their own box). Sampling from these counts gives, for the same page, many groupings
that the engine could have made. No entity label is used, and at test time nothing changes.
"""
import math
import random
from bisect import bisect_right

GAPS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)  # in word heights


def union(boxes):
    x0, y0, x1, y1 = zip(*boxes)
    return [min(x0), min(y0), max(x1), max(y1)]


def right_neighbours(boxes):
    """[(i, j, gap)]: j is the nearest word to the right of i on the same line."""
    out = []
    for i, a in enumerate(boxes):
        best = None
        for j, b in enumerate(boxes):
            h = max(1, min(a[3] - a[1], b[3] - b[1]))
            if i == j or (min(a[3], b[3]) - max(a[1], b[1])) / h < 0.5 or b[0] + b[2] <= a[0] + a[2]:
                continue
            gap = (b[0] - a[2]) / h
            if gap >= -1 and (best is None or gap < best[1]):
                best = (j, gap)
        if best:
            out.append((i, *best))
    return out


class Channel:
    def __init__(self, pages, spread=1.0):
        """pages: [(word boxes, engine boxes)], one engine box per word."""
        self.spread = spread
        joined, total = [1.0] * (len(GAPS) + 1), [2.0] * (len(GAPS) + 1)
        self.shifts = {1: [], 2: [], 3: []}  # by number of words, 3 meaning 3 or more
        n_missed = n_words = 0
        for words, engine in pages:
            missed = [[round(v) for v in w] == [round(v) for v in e] for w, e in zip(words, engine)]
            n_missed += sum(missed)
            n_words += len(words)
            for i, j, gap in right_neighbours(words):
                if missed[i] or missed[j]:
                    continue
                k = bisect_right(GAPS, gap)
                total[k] += 1
                joined[k] += engine[i] == engine[j]
            groups = {}
            for w, e, m in zip(words, engine, missed):
                if not m:
                    groups.setdefault(tuple(e), []).append(w)
            for e, ws in groups.items():
                u = union(ws)
                h = max(1, min(w[3] - w[1] for w in ws))
                self.shifts[min(3, len(ws))].append([(p - q) / h for p, q in zip(e, u)])
        self.missed = n_missed / max(1, n_words)
        self.logit = [math.log(j / (t - j)) for j, t in zip(joined, total)]

    def sample(self, words, rng=None):
        """One box per word. Pages differ in how eagerly the engine joins."""
        rng = rng or random
        lean, parent = rng.gauss(0, self.spread), list(range(len(words)))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        for i, j, gap in right_neighbours(words):
            if rng.random() < 1 / (1 + math.exp(-self.logit[bisect_right(GAPS, gap)] - lean)):
                parent[find(j)] = find(i)
        groups = {}
        for i in range(len(words)):
            groups.setdefault(find(i), []).append(i)
        out = [None] * len(words)
        for members in groups.values():
            if rng.random() < self.missed:
                for i in members:
                    out[i] = list(words[i])
                continue
            shifts = self.shifts[min(3, len(members))] or [[0, 0, 0, 0]]
            u = union([words[i] for i in members])
            h = max(1, min(words[i][3] - words[i][1] for i in members))
            b = [p + h * s for p, s in zip(u, rng.choice(shifts))]
            b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
            for i in members:
                out[i] = list(b)
        return out
