"""Decoding over words with transitions that depend on the layout.

Gold entities almost never start or end between two words that share a box, while the
tagger often cuts there, or even inside a word. The transition table is counted on the
training pages of the same view, so it needs no extra training.
"""
import torch

SMOOTH = 0.1


def words_of(item, boxes):
    """First token of every word, and for each word whether it shares its box with the one before."""
    w = item["word_of"]
    first = [i for i in range(1, len(w)) if w[i] != w[i - 1]]
    return first, [False] + [boxes[a] == boxes[b] for a, b in zip(first, first[1:])]


def transitions(pages, n_labels):
    """pages: (word labels, same-box flags). Returns log P(y | y', same) - log P(y), and the
    same table without the layout, both of shape (2, y', y)."""
    c = torch.full((2, n_labels, n_labels), SMOOTH)
    for y, same in pages:
        for a, b, s in zip(y, y[1:], same[1:]):
            c[int(s), a, b] += 1
    prior = c.sum((0, 1)) / c.sum()
    ratio = lambda x: (x / x.sum(-1, keepdim=True)).log() - prior.log()
    return ratio(c), ratio(c.sum(0, keepdim=True)).expand(2, -1, -1)


def best_path(logp, same, table):
    """Viterbi over words. logp (words, labels)."""
    score, back = logp[0], []
    for t in range(1, len(logp)):
        s, prev = (score[:, None] + table[int(same[t])]).max(0)
        back.append(prev)
        score = s + logp[t]
    y = [int(score.argmax())]
    for prev in reversed(back):
        y.append(int(prev[y[-1]]))
    return y[::-1]


def to_tokens(word_labels, first, n):
    """Word labels to token labels; the rest of a word that starts an entity is inside it."""
    out = [0] * n
    for y, a, b in zip(word_labels, first, first[1:] + [n]):
        out[a:b] = [y] + [y + 1 if y % 2 else y] * (b - a - 1)  # 1 + 2t is B, 2 + 2t is I
    return out
