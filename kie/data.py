"""EC-FUNSD loading, in the JSON format of ROOR-Datasets."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .links import span_targets
from .views import build_view, groupings

OCR_DIR = Path(__file__).resolve().parents[1] / "ocr"  # a data folder may hold its own ocr/
OCR_FILES = {"ocr": "tesseract_lines.json", "paddle": "paddle_lines.json", "easyocr": "easyocr_lines.json",
             "doctr": "doctr_lines.json",
             "ocr_word": "tesseract_words.json", "paddle_word": "paddle_words.json", "doctr_word": "doctr_words.json"}


def load_docs(root, split):
    root = Path(root)
    names = (root / f"data.{split}.txt").read_text().split()
    docs = [json.loads((root / "jsons" / n).read_text()) for n in names]
    for view, name in OCR_FILES.items():
        path = root / "ocr" / name if (root / "ocr").exists() else OCR_DIR / name
        ocr = json.loads(path.read_text()) if path.exists() else {}
        for d in docs:
            if d["uid"] in ocr:
                d.setdefault("ocr_boxes", {})[view] = ocr[d["uid"]]
    return docs


def label_list(root):
    types = (Path(root) / "labels.txt").read_text().split()
    return ["O"] + [f"{p}-{t}" for t in types for p in ("B", "I")]


def holdout_split(docs, n, seed=0):
    """Fixed dev pages taken from the training set, never from the test set."""
    idx = sorted(range(len(docs)), key=lambda i: docs[i]["uid"])
    random.Random(seed).shuffle(idx)
    dev = set(idx[:n])
    return [d for i, d in enumerate(docs) if i not in dev], [docs[i] for i in sorted(dev)]


def fold_split(docs, k, n_folds=5, seed=0):
    """Cross-validation inside the training set: fold k is held out."""
    idx = sorted(range(len(docs)), key=lambda i: docs[i]["uid"])
    random.Random(seed).shuffle(idx)
    dev = set(idx[k::n_folds])
    return [d for i, d in enumerate(docs) if i not in dev], [docs[i] for i in sorted(dev)]


def label_split(docs, frac, seed):
    """Keep the labels of a fraction of the pages. Smaller fractions are subsets of larger ones."""
    idx = sorted(range(len(docs)), key=lambda i: docs[i]["uid"])
    random.Random(1000 + seed).shuffle(idx)
    keep = set(idx[:max(2, round(frac * len(docs)))])
    return [d for i, d in enumerate(docs) if i in keep], [d for i, d in enumerate(docs) if i not in keep]


def encode(doc, tokenizer, labels, max_len):
    """Tokenise once. Boxes are added per view by `boxes_for`."""
    ids, word_of, span = [tokenizer.cls_token_id], [-1], {}
    words = [w for seg in doc["document"] for w in seg["words"]]
    seg_of = {w["id"]: s for s, seg in enumerate(doc["document"]) for w in seg["words"]}
    for i, w in enumerate(words):
        toks = tokenizer(w["text"], add_special_tokens=False)["input_ids"] or [tokenizer.unk_token_id]
        span[w["id"]] = (len(ids), len(ids) + len(toks))
        ids += toks
        word_of += [i] * len(toks)
    if len(ids) > max_len:
        raise ValueError(f"{doc['uid']}: {len(ids)} tokens exceed max_len={max_len}")
    y, multi = [0] * len(ids), set()
    y[0] = -100
    for e in doc["label_entities"]:
        a = min(span[k][0] for k in e["word_idx"])
        b = max(span[k][1] for k in e["word_idx"])
        y[a:b] = [labels.index("I-" + e["label"])] * (b - a)
        y[a] = labels.index("B-" + e["label"])
        if len({seg_of[k] for k in e["word_idx"]}) > 1:
            multi.add((e["label"], a, b))
    seg = [-1 if w < 0 else seg_of[words[w]["id"]] for w in word_of]
    return {"doc": doc, "ids": ids, "word_of": word_of, "seg": seg, "labels": y, "multi": multi,
            "links": span_targets(doc, span, [x[2:] for x in labels[1::2]]) if "label_linkings" in doc else None}


def boxes_for(item, view, rng=None):
    boxes = build_view(item["doc"], view, rng)
    return [[0, 0, 0, 0] if w < 0 else boxes[w] for w in item["word_of"]]


def load_image(root, doc, size=224):
    return image_tensor(Image.open(Path(root) / doc["img"]["fname"]).convert("RGB"), size)


def image_tensor(img, size=224):
    img = img.resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)


def collate(items, views, pad_id, rng=None):
    """Return inputs with bbox of shape (views, batch, length, 4).

    `views` is one list for the whole batch, or one list per item.
    """
    if isinstance(views[0], str):
        views = [views] * len(items)
    n = max(len(it["ids"]) for it in items)
    pad = lambda x, v: x + [v] * (n - len(x))
    sizes = [len(groupings(v)) for vs in views for v in vs]
    groups = {}
    if max(sizes) > 1:  # (views, batch, length, boxes per word, 4); fewer boxes are repeated
        def boxes(it, view):
            names = groupings(view)
            got = [pad(boxes_for(it, v, rng), [0, 0, 0, 0]) for v in names]
            return torch.tensor([got[k % len(got)] for k in range(max(sizes))]).transpose(0, 1)
        groups["groups"] = torch.stack([torch.stack([boxes(it, vs[k]) for it, vs in zip(items, views)]) for k in range(len(views[0]))])
    return groups | {
        "input_ids": torch.tensor([pad(it["ids"], pad_id) for it in items]),
        "attention_mask": torch.tensor([pad([1] * len(it["ids"]), 0) for it in items]),
        "labels": torch.tensor([pad(it["labels"], -100) for it in items]),
        "pixel_values": torch.stack([it["image"] for it in items]),
        "bbox": torch.tensor([
            [pad(boxes_for(it, vs[k], rng), [0, 0, 0, 0]) for it, vs in zip(items, views)]
            for k in range(len(views[0]))
        ]),
    }
