import torch
import torch.nn.functional as F
from transformers import LayoutLMv3ForTokenClassification


def extend_positions(model, max_len):
    """Allow max_len text tokens by repeating the learned 1D position table.

    Same trick as the EC-FUNSD baselines, so no page has to be cut.
    """
    emb = model.layoutlmv3.embeddings
    old = emb.position_embeddings
    first = old.padding_idx + 1
    usable = old.num_embeddings - first
    if max_len <= usable:
        return model
    new = torch.nn.Embedding(first + max_len, old.embedding_dim, padding_idx=old.padding_idx)
    with torch.no_grad():
        new.weight[:first] = old.weight[:first]
        for s in range(0, max_len, usable):
            n = min(usable, max_len - s)
            new.weight[first + s:first + s + n] = old.weight[first:first + n]
    emb.position_embeddings = new
    emb.register_buffer("position_ids", torch.arange(first + max_len).expand((1, -1)), persistent=False)
    model.config.max_position_embeddings = first + max_len
    return model


def build_model(name, labels, max_len):
    model = LayoutLMv3ForTokenClassification.from_pretrained(name, num_labels=len(labels))
    return extend_positions(model, max_len)


def view_logits(model, batch, states=False):
    """Logits of shape (views, batch, length, classes) in one forward pass.

    With states=True also the last hidden states, (views, batch, length, dim).
    """
    v, b, n, _ = batch["bbox"].shape
    rep = lambda x: x.unsqueeze(0).expand(v, *x.shape).reshape(v * b, *x.shape[1:])
    out = model(input_ids=rep(batch["input_ids"]), attention_mask=rep(batch["attention_mask"]),
                pixel_values=rep(batch["pixel_values"]), bbox=batch["bbox"].reshape(v * b, n, 4), output_hidden_states=states)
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
