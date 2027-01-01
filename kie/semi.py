"""Learning from pages without labels.

Every method turns the prediction on the weak view of a page (boxes of the OCR engine, text as
it is) into a set of allowed labels per token, and trains the strong view (boxes cut and joined
at random, some words masked) to put its probability on that set:

fixmatch    one label where the confidence reaches 0.95 (Sohn et al., 2020)
freematch   thresholds that follow the model's confidence, overall and per class, and a term that
            keeps the predictions spread over the classes (Wang et al., 2023)
crmsp       confidence reweighted towards rare classes, and a contrastive term against class
            prototypes with the K likeliest classes merged (Zhang et al., 2024). No code is public;
            what the paper leaves open is set here: M(x) = 1 - x, smoothing 0.99, queues of 256
            features, a linear projection to 128, targets without gradient.
simmatch    labels and similarities to labelled tokens correct each other (Zheng et al., 2022), with
            the same queues and projection as crmsp, temperature 0.1 and smoothing 0.9
pseudo      labels fixed beforehand by scripts/pseudo_labels.py. A token can have a trusted
            boundary, a trusted type, or both: the set then holds every label that agrees.
            With --swap the doubtful bands of a page are replaced by labelled ones (kie/swap.py).
labelled    control: the same loss and swaps, but on the labelled pages themselves
"""
import torch
import torch.nn.functional as F

METHODS = ("fixmatch", "freematch", "crmsp", "simmatch", "pseudo", "labelled")

MEMORY = ("crmsp", "simmatch")  # methods that keep features of labelled tokens


def allowed_loss(logits, allowed, valid):
    """Mean over valid tokens of -log P(allowed set). A set that holds everything costs nothing."""
    logp = logits.float().log_softmax(-1)
    loss = -logp.masked_fill(~allowed, -torch.inf).logsumexp(-1).masked_fill(~valid, 0.0)
    return loss.sum() / valid.sum().clamp(min=1)


def soft_tokens(q, word_of):
    """Word probabilities (words, labels) to tokens: the rest of a word cannot begin an entity. Zero off the words."""
    inside = q.clone()
    inside[:, 2::2] += q[:, 1::2]
    inside[:, 1::2] = 0
    out = torch.zeros(len(word_of), q.shape[1])
    for i, w in enumerate(word_of):
        if w >= 0:
            out[i] = (inside if i and word_of[i - 1] == w else q)[w]
    return out


def soft_loss(logits, q, valid):
    """Cross entropy against fixed probabilities, mean over valid tokens."""
    loss = -(q * logits.float().log_softmax(-1)).sum(-1)
    return loss.masked_fill(~valid, 0.0).sum() / valid.sum().clamp(min=1)


def one_label(y, n_labels, keep):
    """Allowed sets with only y where keep, and no constraint elsewhere."""
    return F.one_hot(y, n_labels).bool() | ~keep.unsqueeze(-1)


def allowed_labels(boundary, kind, n_labels):
    """Sets for one word. boundary "B", "I", "O" or None; kind a type index or None. None is unknown."""
    out = [True] * n_labels
    for k in range(n_labels):
        role, typ = ("O", None) if k == 0 else ("BI"[(k - 1) % 2], (k - 1) // 2)
        out[k] = (boundary is None or role == boundary) and (kind is None or typ == kind)
    return out


def word_sets_to_tokens(sets, word_of, valid_from=1):
    """Word sets to token sets: the later tokens of a word continue whatever entity it is in."""
    n = len(sets[0])
    out = [[True] * n]
    for i in range(valid_from, len(word_of)):
        s = sets[word_of[i]]
        if word_of[i] == word_of[i - 1]:
            s = [s[0]] + [x for k in range(1, n, 2) for x in (False, s[k] or s[k + 1])]
        out.append(s)
    return out


def mask_words(ids, word_of, mask_id, rng, rate=0.1):
    hidden = {w for w in set(word_of) if w >= 0 and rng.random() < rate}
    return [mask_id if w in hidden else x for x, w in zip(ids, word_of)]


class SelfTraining(torch.nn.Module):
    """State of the three online methods. Call with the logits and states of both views."""

    def __init__(self, method, n_labels, dim, threshold=0.95, decay=0.99, k=5, queue=256):
        super().__init__()
        self.method, self.n, self.threshold, self.decay, self.k = method, n_labels, threshold, decay, min(k, n_labels - 1)
        self.register_buffer("p_model", torch.full((n_labels,), 1 / n_labels))
        self.register_buffer("hist", torch.full((n_labels,), 1 / n_labels))
        self.register_buffer("level", torch.tensor(1 / n_labels))
        if method in MEMORY:
            self.project = torch.nn.Linear(dim, 128)
            self.register_buffer("queue", torch.zeros(n_labels, queue, 128))
            self.register_buffer("filled", torch.zeros(n_labels, dtype=torch.long))

    def _smooth(self, name, new):
        setattr(self, name, self.decay * getattr(self, name) + (1 - self.decay) * new)

    @torch.no_grad()
    def remember(self, logits, states, labels):
        """Labelled batch: class frequencies and features for the prototypes."""
        ok = labels != -100
        self._smooth("p_model", logits[ok].float().softmax(-1).mean(0))
        z = F.normalize(self.project(states[ok].float()), dim=-1)
        for c in labels[ok].unique().tolist():
            new = z[labels[ok] == c][: self.queue.shape[1]]
            at = (self.filled[c] + torch.arange(len(new), device=new.device)) % self.queue.shape[1]
            self.queue[c, at] = new
            self.filled[c] += len(new)

    def forward(self, weak, strong, valid, weak_states=None, strong_states=None):
        """Returns the loss and the share of tokens that got a label."""
        p = weak.detach().float().softmax(-1)
        if self.method == "crmsp":
            p = p * (1 - self.p_model)
            p = p / p.sum(-1, keepdim=True)
        if self.method == "simmatch" and (self.filled > 0).all():
            return self._similar(p, strong, valid, weak_states, strong_states)
        conf, y = p.max(-1)
        limit = self.threshold
        if self.method == "freematch":
            self._smooth("level", conf[valid].mean())
            self._smooth("p_model", p[valid].mean(0))
            self._smooth("hist", torch.bincount(y[valid], minlength=self.n).float() / valid.sum().clamp(min=1))
            limit = (self.p_model / self.p_model.max() * self.level)[y]
        keep = valid & (conf >= limit)
        loss = allowed_loss(strong, one_label(y, self.n, keep), valid)
        if self.method == "freematch" and keep.any():
            q = strong[keep].float().softmax(-1)
            h = torch.bincount(q.argmax(-1), minlength=self.n).float() / keep.sum()
            norm = lambda x: x / x.sum()
            target, mine = norm(self.p_model / self.hist.clamp(min=1e-3)), norm(q.mean(0) / h.clamp(min=1e-3))
            loss = loss + 0.01 * (target * (mine + 1e-9).log()).sum()  # the paper's fairness term: minus cross-entropy
        if self.method == "crmsp" and (self.filled > 0).all():
            loss = loss + self._contrast(p[valid], weak_states[valid], strong_states[valid])
        return loss, (keep.sum() / valid.sum().clamp(min=1)).item()

    def _contrast(self, p, weak_states, strong_states):
        size = self.filled.clamp(max=self.queue.shape[1]).float()
        total = self.queue.sum(1)  # (classes, dim); empty places are zero
        top = torch.zeros_like(p, dtype=torch.bool).scatter_(1, p.topk(self.k, -1).indices, True)
        merged = F.normalize(top.float() @ total / (top.float() @ size)[:, None], dim=-1)
        single = F.normalize(total / size[:, None], dim=-1)

        def score(states):
            z = F.normalize(self.project(states.float()), dim=-1)
            return torch.cat([(z * merged).sum(-1, keepdim=True), (z @ single.T).masked_fill(top, -torch.inf)], 1)
        with torch.no_grad():
            target = score(weak_states).argmax(-1)
        return F.cross_entropy(score(strong_states), target)

    def _similar(self, p, strong, valid, weak_states, strong_states):
        """SimMatch: soft labels smoothed by neighbours, neighbours reweighted by labels."""
        size = self.filled.clamp(max=self.queue.shape[1])
        used = torch.arange(self.queue.shape[1], device=p.device)[None] < size[:, None]  # (classes, places)
        memory, owner = self.queue[used], used.nonzero()[:, 0]

        def near(states):
            return (F.normalize(self.project(states.float()), dim=-1) @ memory.T / 0.1).log_softmax(-1)
        p = p[valid]
        with torch.no_grad():
            q = near(weak_states[valid]).exp()
            by_class = torch.zeros_like(p).index_add_(1, owner, q)
            target = q * p[:, owner]
            target = target / target.sum(-1, keepdim=True).clamp(min=1e-9)
            p = 0.9 * p + 0.1 * by_class
            keep = p.max(-1).values >= self.threshold
        loss = (-(p * strong[valid].float().log_softmax(-1)).sum(-1) * keep).sum() / len(p)
        return loss - (target * near(strong_states[valid])).sum(-1).mean(), keep.float().mean().item()
