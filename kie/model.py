import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification


def extend_positions(model, max_len):
    """Allow max_len text tokens by repeating the learned 1D position tables.

    Same trick as the EC-FUNSD baselines, so no page has to be cut. Works for LayoutLMv3,
    LiLT (which has a second table in its layout stream) and LayoutLM.
    """
    size, longest = model.config.max_position_embeddings, None
    for part in list(model.modules()):
        for name in ("position_embeddings", "box_position_embeddings"):
            old = getattr(part, name, None)
            if not isinstance(old, torch.nn.Embedding) or old.num_embeddings != size:
                continue
            first = 0 if old.padding_idx is None else old.padding_idx + 1
            usable = size - first
            if max_len <= usable:
                return model
            new = torch.nn.Embedding(first + max_len, old.embedding_dim, padding_idx=old.padding_idx)
            with torch.no_grad():
                new.weight[:first] = old.weight[:first]
                for s in range(0, max_len, usable):
                    n = min(usable, max_len - s)
                    new.weight[first + s:first + s + n] = old.weight[first:first + n]
            setattr(part, name, new)
            longest = first + max_len
            if hasattr(part, "position_ids"):
                part.register_buffer("position_ids", torch.arange(longest).expand((1, -1)), persistent=False)
    if longest is None:
        raise ValueError("no 1D position table found")
    model.config.max_position_embeddings = longest
    return model


def several_boxes(model, learn=False):
    """Let a LayoutLMv3 word have several boxes at once (batch["groups"]), in one pass.

    Box embeddings and the spatial attention bias are averaged over the boxes. With one box, or the same
    box repeated, nothing changes. With learn=True the embeddings are weighted by a softmax over a linear
    score of the box, which starts uniform.
    """
    emb, enc = model.layoutlmv3.embeddings, model.layoutlmv3.encoder

    # new classes, not patched instances: a deep copy of the model (the averaged teacher) must use its own tables
    class Embeddings(type(emb)):
        groups = None

        def calculate_spatial_position_embeddings(self, bbox):
            one = super().calculate_spatial_position_embeddings
            if self.groups is None:
                return one(bbox)
            each = torch.stack([one(g) for g in self.groups.unbind(2)], 2)
            if not hasattr(self, "box_score"):
                return each.mean(2)
            return (each * self.box_score(each).softmax(2)).sum(2)

    class Encoder(type(enc)):
        groups = None

        def _cal_2d_pos_emb(self, bbox):
            one = super()._cal_2d_pos_emb
            if self.groups is None:
                return one(bbox)
            n, total = self.groups.shape[1], 0
            for g in self.groups.unbind(2):
                total = total + one(torch.cat([g, bbox[:, n:].to(g.dtype)], 1))
            return total / self.groups.shape[2]

    emb.__class__, enc.__class__ = Embeddings, Encoder
    if learn:
        emb.box_score = torch.nn.Linear(model.config.hidden_size, 1, bias=False)
        torch.nn.init.zeros_(emb.box_score.weight)
    return model


def build_model(name, labels, max_len, learn_boxes=False):
    model = AutoModelForTokenClassification.from_pretrained(name, num_labels=len(labels))
    model = extend_positions(model, max_len)
    return several_boxes(model, learn_boxes) if model.config.model_type == "layoutlmv3" else model


def view_logits(model, batch, states=False):
    """Logits of shape (views, batch, length, classes) in one forward pass.

    With states=True also the last hidden states, (views, batch, length, dim).
    """
    v, b, n, _ = batch["bbox"].shape
    rep = lambda x: x.unsqueeze(0).expand(v, *x.shape).reshape(v * b, *x.shape[1:])
    image = {"pixel_values": rep(batch["pixel_values"])} if model.config.model_type == "layoutlmv3" else {}
    pooled = (model.layoutlmv3.embeddings, model.layoutlmv3.encoder) if "groups" in batch else ()
    for part in pooled:
        part.groups = batch["groups"].reshape(v * b, n, -1, 4)
    out = model(input_ids=rep(batch["input_ids"]), attention_mask=rep(batch["attention_mask"]), **image, bbox=batch["bbox"].reshape(v * b, n, 4), output_hidden_states=states)
    for part in pooled:
        part.groups = None
    logits = out.logits[:, :n].reshape(v, b, n, -1)
    return (logits, out.hidden_states[-1][:, :n].reshape(v, b, n, -1)) if states else logits


def consensus_loss(logits, labels, lam):
    """Cross-entropy on every view plus lam * generalised Jensen-Shannon divergence.

    The divergence is the mean KL from each view to the average prediction, over
    labelled tokens. It is zero only when all views agree.
    """
    v = logits.shape[0]
    logits = logits.float()
    ce = F.cross_entropy(logits.flatten(0, 2), labels.unsqueeze(0).expand(v, -1, -1).flatten(), ignore_index=-100)
    logp = logits[:, labels != -100].log_softmax(-1)
    mean = torch.logsumexp(logp, 0) - torch.log(torch.tensor(float(v), device=logp.device))
    js = (logp.exp() * (logp - mean)).sum(-1).mean()
    return ce + lam * js, ce.detach(), js.detach()


def consensus_predict(logits):
    """Combine views by averaging their class probabilities."""
    return logits.float().softmax(-1).mean(0).argmax(-1)
