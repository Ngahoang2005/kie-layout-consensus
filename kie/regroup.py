"""Which box gaps to change in the next pass, from the word probabilities found so far.

p is (words, labels) with labels O, B-1, I-1, B-2, ...; edges[i] says whether a box edge lies before word i.
Every rule returns the set of words whose gap before them flips (cut if it was joined, joined if it was cut).
"""
import numpy as np


def gaps(p):
    """For each word: probability that it continues an entity, and that an entity starts or ends right before it."""
    inside, out = p[:, 2::2].sum(1), p[:, 0]
    before = np.concatenate([[1.0], out[:-1]])
    return inside, p[:, 1::2].sum(1) + out * (1 - before)


def post(p, edges, rng, k, heat=2.0):
    """Draw the grouping from the prediction: one box per entity. Flattened by `heat`; gaps between outside words stay."""
    inside, border = gaps(p)
    probs = np.stack([inside, border, np.clip(1 - inside - border, 1e-9, None)], 1) ** (1 / heat)
    probs /= probs.sum(1, keepdims=True)
    flip = set()
    for i in range(1, len(p)):
        u = rng.random()
        want = False if u < probs[i, 0] else True if u < probs[i, 0] + probs[i, 1] else edges[i]
        if want != edges[i]:
            flip.add(i)
    return flip


def unsure(p, edges, rng, k, share=0.3, rate=0.5):
    """Random changes, but only at the gaps where it is least clear whether an entity goes on."""
    inside, _ = gaps(p)
    order = np.argsort(np.abs(inside[1:] - 0.5), kind="stable")[: max(1, int(share * (len(p) - 1)))] + 1
    return {int(i) for i in order if rng.random() < rate}


def against(p, edges, rng, k, rate=0.5):
    """Random changes, but only at the gaps where the box edge agrees with the prediction, so that it has to do without."""
    inside, border = gaps(p)
    agree = [i for i in range(1, len(p)) if (border[i] > 0.5 and edges[i]) or (inside[i] > 0.5 and not edges[i])]
    return {i for i in agree if rng.random() < rate}


RULES = {"post": post, "unsure": unsure, "against": against}
