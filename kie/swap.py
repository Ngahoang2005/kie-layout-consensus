"""Replace the doubtful parts of a page with labelled parts of other pages.

A filter for pseudo labels leaves holes: the student gets no signal where the teacher was wrong,
and it sees the gold labels only on the few pages they came from. Here a page is cut into bands,
full-width strips that no word and no entity crosses. The bands whose labels are open (see
scripts/make_sets.py) give way to bands with gold labels from labelled pages, of about the
same height and place on the page. Words, boxes, labels and image move together.
"""
import numpy as np
from PIL import Image

from .data import encode
from .metric import decode
from .semi import word_sets_to_tokens
from .views import word_view

WIDTH = 448  # of the stored images, which are scaled to 224 x 224 in the end


class Page:
    """allowed: (words, labels) sets. y: one label index per word, for the entities.
    judge: other sets that say which words are in doubt (default: allowed)."""

    def __init__(self, root, doc, allowed, y, labels, judge=None):
        self.uid, self.w, self.h = doc["uid"], doc["img"]["width"], doc["img"]["height"]
        self.text = [w["text"] for seg in doc["document"] for w in seg["words"]]
        self.boxes = np.array(word_view(doc), float)
        self.ocr = np.array(doc["ocr_boxes"]["ocr"], float)
        self.allowed = np.asarray(allowed, bool)
        spans = [(a, b) for _, a, b in decode([labels[i] for i in y])]
        self.edges, self.band = bands(self.boxes, spans, self.h)
        img = Image.open(f"{root}/{doc['img']['fname']}").convert("RGB")
        self.image = img.resize((WIDTH, round(WIDTH * self.h / self.w)), Image.BICUBIC)
        open_words = np.asarray(self.allowed if judge is None else judge, bool).sum(1) > 1
        self.doubt = np.array([open_words[self.band == k].mean() for k in range(len(self.edges) - 1)])


def bands(boxes, spans, height, slack=0.15):
    """Edges of the bands and the band of every word. Words may overlap a little across an edge."""
    size = slack * (boxes[:, 3] - boxes[:, 1])
    top, bottom = boxes[:, 1] + size, boxes[:, 3] - size
    rows = [(top[i], bottom[i]) for i in range(len(boxes))] + [(top[a:b].min(), bottom[a:b].max()) for a, b in spans]
    groups = []
    for a, b in sorted(rows):
        if groups and a < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], b)
        else:
            groups.append([a, b])
    edges = np.array([0.0] + [(p[1] + q[0]) / 2 for p, q in zip(groups, groups[1:])] + [float(height)])
    return edges, np.clip(np.searchsorted(edges, (top + bottom) / 2, side="right") - 1, 0, len(edges) - 2)


def gold_labels(doc, labels):
    at = {w["id"]: i for i, w in enumerate(w for seg in doc["document"] for w in seg["words"])}
    y = np.zeros(len(at), int)
    for e in doc["label_entities"]:
        i = [at[k] for k in e["word_idx"]]
        y[min(i): max(i) + 1] = labels.index("I-" + e["label"])
        y[min(i)] = labels.index("B-" + e["label"])
    return y


def gold_page(root, doc, labels):
    y = gold_labels(doc, labels)
    return Page(root, doc, np.eye(len(labels), dtype=bool)[y], y, labels)


def place(page):
    """Middle and height of every band, relative to the page. Similar heights keep the page's length."""
    e = page.edges / page.h
    return np.c_[(e[1:] + e[:-1]) / 2, 2 * (e[1:] - e[:-1])]


def choose(page, rate, by, rng):
    """Which bands go: the most doubtful ones, or as many at random."""
    n = len(page.doubt)
    order = rng.sample(range(n), n)
    if by == "doubt":
        order.sort(key=lambda k: -page.doubt[k])  # stable: ties stay in random order
    return set(order[: round(rate * n)])


def swap(page, donors, rate, by, rng, max_words=450):
    """A new page as (doc, allowed sets, image). donors are other pages, usually gold ones."""
    out_bands = choose(page, rate, by, rng)
    order = list(dict.fromkeys(page.band.tolist()))  # bands by their first word
    pieces, top = {}, 0.0
    size = len(page.text)
    for k in range(len(page.doubt)):
        src, j = page, k
        if k in out_bands:
            here = place(page)[k]
            donor = donors[rng.randrange(len(donors))]
            near = np.abs(place(donor) - here).sum(1).argsort(kind="stable")
            near = near[donor.doubt[near] <= max(0.2, donor.doubt.min())]  # gold pages have no doubt
            pick = int(rng.choice(near[:3]))
            new = size - (page.band == k).sum() + (donor.band == pick).sum()
            if new <= max(max_words, len(page.text)):
                src, j, size = donor, pick, new
        scale = page.w / src.w
        a, b = src.edges[j], src.edges[j + 1]
        pieces[k] = (src, np.flatnonzero(src.band == j), a, b, scale, top)
        top += (b - a) * scale
    words, ocr, allowed = [], [], []
    for k in order:
        src, idx, a, b, scale, at = pieces[k]
        move = lambda v: np.c_[v[:, 0] * scale, (v[:, 1].clip(a, b) - a) * scale + at, v[:, 2] * scale, (v[:, 3].clip(a, b) - a) * scale + at]
        for i, box in zip(idx, move(src.boxes[idx])):
            words.append({"id": len(words), "text": src.text[i], "box": box.tolist()})
        ocr += move(src.ocr[idx]).tolist()
        allowed.append(src.allowed[idx])
    image = Image.new("RGB", (WIDTH, max(1, round(top / page.w * WIDTH))), "white")
    for src, _, a, b, scale, at in pieces.values():
        s = src.image.height / src.h
        y0, y1 = round(at / page.w * WIDTH), round((at + (b - a) * scale) / page.w * WIDTH)
        if y1 > y0:
            image.paste(src.image.resize((WIDTH, y1 - y0), Image.BILINEAR, box=(0, a * s, WIDTH, max(b * s, a * s + 1e-3))), (0, y0))
    doc = {"uid": page.uid, "img": {"width": page.w, "height": top}, "label_entities": [], "ocr_boxes": {"ocr": ocr},
           "document": [{"box": w["box"], "words": [w]} for w in words]}
    return doc, np.concatenate(allowed), image


def swapped_item(page, donors, rate, by, rng, tokenizer, labels, max_len, to_tensor):
    """The new page in the form of kie.data.encode, or None if it is too long."""
    doc, allowed, image = swap(page, [d for d in donors if d is not page], rate, by, rng)
    try:
        item = encode(doc, tokenizer, labels, max_len)
    except ValueError:
        return None
    return dict(item, image=to_tensor(image), allowed=word_sets_to_tokens(allowed.tolist(), item["word_of"]), labels=None)
