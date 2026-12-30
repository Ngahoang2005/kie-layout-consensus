"""Joint inference of entity types and links on predicted spans.

In EC-FUNSD almost every link joins a question to an answer or a header to a
question, so the links say something about the types. A head on top of the
encoder scores the type of a span and its parent. At test time the spans come from
the BIO tagger, and mean-field updates make types and links agree. The type "O"
lets a span be dropped.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOOTH = 1.0


def span_targets(doc, span_of, types):
    """Gold spans, their types, and their parents. Runs of other words are "O" spans.

    span_of maps a word id to its token range. Parent -1 is the root.
    """
    spans, kind, index, inside = [], [], {}, set()
    for e in doc["label_entities"]:
        index[e["entity_id"]] = len(spans)
        spans.append((min(span_of[w][0] for w in e["word_idx"]), max(span_of[w][1] for w in e["word_idx"])))
        kind.append(types.index(e["label"]))
        inside |= set(e["word_idx"])
    for seg in doc["document"]:
        run = []
        for w in [w["id"] for w in seg["words"]] + [None]:
            if w is not None and w not in inside:
                run.append(w)
            elif run:
                spans.append((span_of[run[0]][0], span_of[run[-1]][1]))
                kind.append(len(types))
                run = []
    parents = [set() for _ in spans]
    for a, b in doc["label_linkings"]:
        parents[index[b]].add(index[a])
    return {"spans": spans, "kind": kind, "parents": [sorted(p) or [-1] for p in parents]}


def compatibility(targets, n_types):
    """log P(parent type, child type) / P(parent type) P(child type); the last row is the root."""
    c = torch.full((n_types + 1, n_types), SMOOTH)
    for t in targets:
        for k, ps in zip(t["kind"], t["parents"]):
            for p in ps:
                c[n_types if p < 0 else t["kind"][p], k] += 1
    p = c / c.sum()
    return (p / (p.sum(1, keepdim=True) * p.sum(0, keepdim=True))).log()


class LinkHead(nn.Module):
    def __init__(self, dim, n_types, hidden=256):
        super().__init__()
        self.kind = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, n_types))
        self.child = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, hidden), nn.GELU())
        self.parent = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, hidden), nn.GELU())
        self.pair = nn.Parameter(torch.zeros(hidden, hidden))
        self.place = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 1))
        self.root = nn.Linear(hidden, 1)

    def forward(self, states, boxes, spans):
        """states (length, dim), boxes (length, 4) in 0..1000. Returns type and parent logits."""
        h = torch.stack([states[a:b].mean(0) for a, b in spans])
        b = torch.stack([torch.cat([boxes[a:b, :2].amin(0), boxes[a:b, 2:].amax(0)]) for a, b in spans]).to(h.dtype) / 1000
        c, p = self.child(h), self.parent(h)
        n = len(spans)
        d = b[None] - b[:, None]  # parent minus child
        gap = torch.stack([b[:, None, 0] - b[None, :, 2], b[:, None, 1] - b[None, :, 3]], -1)
        score = c @ self.pair @ p.T / c.shape[1] ** 0.5 + self.place(torch.cat([d, gap], -1)).squeeze(-1)
        score = score.masked_fill(torch.eye(n, dtype=torch.bool, device=h.device), -1e4)
        return self.kind(h), torch.cat([score, self.root(c)], 1)  # last column: no parent


def link_loss(kind_logits, parent_logits, target):
    kind = torch.tensor(target["kind"], device=kind_logits.device)
    allowed = torch.zeros_like(parent_logits, dtype=torch.bool)
    for i, ps in enumerate(target["parents"]):
        for p in ps:
            allowed[i, p] = True
    logp = parent_logits.float().log_softmax(1).masked_fill(~allowed, -1e4)
    return F.cross_entropy(kind_logits.float(), kind) - logp.logsumexp(1).mean()


def mean_field(unary, parent_logits, compat, beta=1.0, steps=10):
    """Type distribution of every span given its own evidence and that of its linked spans."""
    n, k = unary.shape
    link = parent_logits.float().softmax(1)
    q = unary.softmax(1)
    for _ in range(steps):
        up = link[:, :n] @ (q @ compat[:k]) + link[:, n:] * compat[k]  # from the parent, or the root
        down = link[:, :n].T @ (q @ compat[:k].T)  # from the children
        q = (0.5 * (unary + beta * (up + down)).softmax(1) + 0.5 * q)
    return q


def gold_parent_logits(parent_logits, pos, target, n_types, root=True):
    """Parent logits with gold links put in, to measure how far perfect links could go.

    A predicted span stands for the gold entity it overlaps most. Rows stay predicted when
    the span matches no entity, when its gold parent was not found, or, with root=False,
    when it has no gold parent.
    """
    ents = [i for i, k in enumerate(target["kind"]) if k < n_types]
    size = lambda x, i: min(x[1], target["spans"][i][1]) - max(x[0], target["spans"][i][0])
    of = [max(ents, key=lambda i: size(x, i), default=None) for x in pos]
    of = [i if i is not None and size(x, i) > 0 else None for x, i in zip(pos, of)]
    out = parent_logits.float().clone()
    for c, i in enumerate(of):
        if i is None:
            continue
        if target["parents"][i] == [-1]:
            cols = [len(pos)] if root else []
        else:
            cols = [j for j, k in enumerate(of) if k in target["parents"][i] and j != c]
        if cols:
            out[c] = -1e4
            out[c, cols] = 0.0
    return out


def link_accuracy(parent_logits, pos, target, n_types):
    """[right, all] for entities with a gold parent, then for entities without one.

    Only spans whose boundaries are right count."""
    at = {tuple(x): i for i, x in enumerate(target["spans"]) if target["kind"][i] < n_types}
    of = [at.get(tuple(x)) for x in pos] + [-1]
    out = [0, 0, 0, 0]
    for c, p in enumerate(parent_logits.argmax(1).tolist()):
        if of[c] is not None:
            k = 2 * (target["parents"][of[c]] == [-1])
            out[k] += of[p] in target["parents"][of[c]]
            out[k + 1] += 1
    return out


def bio_evidence(logits, spans, n_types):
    """log P(type) of each span by the tagger, with "O" last. Label ids: 0 = O, 1+2t = B, 2+2t = I."""
    p = logits.float().softmax(-1)
    per_type = torch.stack([p[:, 1 + 2 * t] + p[:, 2 + 2 * t] for t in range(n_types)] + [p[:, 0]], 1)
    lp = per_type.clamp_min(1e-6).log()
    return torch.stack([lp[a:b].mean(0) for a, b in spans]).log_softmax(1)
