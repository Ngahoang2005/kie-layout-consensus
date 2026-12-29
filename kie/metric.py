"""Exact-match entity F1 over token spans.

Decoding follows the public ROOR evaluation: an I- tag without a B- opens an
entity, and a change of type closes the current one.
"""


def decode(tags, offset=0):
    """tags: list of label strings. Returns {(type, start, end)}."""
    out, cur, start = set(), None, 0
    for i, t in enumerate(list(tags) + ["O"]):
        kind, typ = (t[0], t[2:]) if t != "O" else ("O", None)
        if cur is not None and (kind != "I" or typ != cur):
            out.add((cur, start + offset, i + offset))
            cur = None
        if kind != "O" and cur is None:
            cur, start = typ, i
    return out


def doc_counts(pred, gold, multi=frozenset(), seg=None):
    """seg gives the segment of every token, to count predictions that cross segments."""
    crossing = sum(len(set(seg[a:b])) > 1 for _, a, b in pred) if seg else 0
    return {"tp": len(pred & gold), "pred": len(pred), "gold": len(gold),
            "multi_tp": len(pred & set(multi)), "multi_gold": len(multi), "multi_pred": crossing}


def scores(counts):
    s = {k: sum(c.get(k, 0) for c in counts) for k in ("tp", "pred", "gold", "multi_tp", "multi_gold", "multi_pred")}
    p, r = s["tp"] / max(1, s["pred"]), s["tp"] / max(1, s["gold"])
    return {"f1": 100 * 2 * p * r / (p + r) if p + r else 0.0, "precision": 100 * p, "recall": 100 * r,
            "cross_segment_recall": 100 * s["multi_tp"] / max(1, s["multi_gold"]),
            "cross_segment_precision": 100 * s["multi_tp"] / max(1, s["multi_pred"]),
            "cross_segment_f1": 200 * s["multi_tp"] / max(1, s["multi_gold"] + s["multi_pred"])}
