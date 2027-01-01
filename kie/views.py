"""Layout views: different box assignments for the same words.

A view maps every word of a page to the box the model sees for it. Text, order
and labels never change between views, so predictions can be compared token by
token.

segment  box of the annotated segment (standard fine-tuning input)
word     the word's own box ("generalization" input of Zhang et al., EACL 2026)
line     box of a text line rebuilt from word boxes only, so it needs no
         segment annotation and is available at test time
noisy    split, rotated and shifted segments (their "robustness" input)
ocr      box of the text line found by a real OCR engine, Tesseract (scripts/make_ocr_boxes.py)
paddle, easyocr, doctr   the same with other engines

ocr_group, paddle_group   the engine's grouping of words, drawn with the annotated word boxes:
         what is left of its errors when no box is shifted. The words it misses stay single.

ocr_word, paddle_word, doctr_word   the engine's boxes taken word by word, so that its grouping is gone
ocr_cut, paddle_cut, doctr_cut   the engine's boxes, cut and joined again at random without
         any annotation: the cheap alternative to asking a second engine

The parts of `noisy`, and one error it lacks, taken one at a time:

split    segments cut into pieces, nothing moved
jitter   segments shifted, nothing cut
merge    close neighbouring segments joined at random

Three more views exist for training only:

boundary         segments re-cut so that box edges say less about entity edges
random_boundary  as many cuts and merges per page, placed without the labels
channel          groupings sampled from a model of what Tesseract does (kie/channel.py)
"""
import math
import random
from functools import partial

from .channel import union

CUT_RATES = tuple(f"{base}_cut{rate}" for base in ("segment", "word", "ocr", "paddle") for rate in (10, 50))  # in percent
FLIPS = tuple(f"{base}_flip" for base in ("segment", "word", "ocr", "paddle"))
POOLS = tuple(f"{kind}_{base}" for base in ("segment", "word", "ocr", "paddle") for kind in ("pool8", "pool20", "pair", "pairc"))
TEST_VIEWS = ("segment", "word", "line", "noisy", "ocr", "paddle", "easyocr", "doctr", "split", "jitter", "merge", "ocr_group", "paddle_group",
              "ocr_cut", "paddle_cut", "doctr_cut", "segment_cut", "word_cut", *CUT_RATES, *FLIPS, *POOLS, "ocr_word", "paddle_word", "doctr_word",
              "ocr_probe", "ocr_drop", "ocr_drop20", "ocr_drop30")
RANDOM_VIEWS = ("noisy", "split", "jitter", "merge", "ocr_cut", "paddle_cut", "doctr_cut", "segment_cut", "word_cut", *CUT_RATES, "ocr_probe", "ocr_drop", "ocr_drop20", "ocr_drop30")
TRAIN_ONLY_VIEWS = ("boundary", "random_boundary", "channel")
VIEWS = TEST_VIEWS + TRAIN_ONLY_VIEWS
BOUNDARY_RATE = 0.5
SEGMENT_FREE_VIEWS = ("word", "line")


def _words(doc):
    return [w for seg in doc["document"] for w in seg["words"]]


def segment_view(doc, rng=None):
    return [list(seg["box"]) for seg in doc["document"] for _ in seg["words"]]


def word_view(doc, rng=None):
    return [list(w["box"]) for w in _words(doc)]


def line_view(doc, rng=None, min_overlap=0.5, max_gap=1.0):
    """Join horizontal neighbours that overlap vertically and sit close together.

    max_gap is measured in units of the smaller word height.
    """
    boxes = word_view(doc)
    lines = []  # each line is a list of word indices, left to right
    for i in sorted(range(len(boxes)), key=lambda k: (boxes[k][0], boxes[k][1])):
        x0, y0, _, y1 = boxes[i]
        best, best_gap = None, None
        for line in lines:
            _, ly0, lx1, ly1 = boxes[line[-1]]
            height = max(1, min(y1 - y0, ly1 - ly0))
            overlap = (min(y1, ly1) - max(y0, ly0)) / height
            gap = (x0 - lx1) / height
            if overlap >= min_overlap and -1.0 <= gap <= max_gap:
                if best is None or abs(gap) < best_gap:
                    best, best_gap = line, abs(gap)
        if best is None:
            lines.append([i])
        else:
            best.append(i)
    out = [None] * len(boxes)
    for line in lines:
        box = union([boxes[i] for i in line])
        for i in line:
            out[i] = list(box)
    return out


def noisy_view(doc, rng=None):
    """Our reading of Appendix E of Zhang et al. (Findings of EACL 2026).

    Segment lengths ~ Exp(0.1), counted here in words; rotation U(-5, 5) degrees
    about the centre; each side shifted by N(0, U(5, 20)^2) pixels. The paper
    does not state the unit of the split length.
    """
    rng = rng or random
    out = []
    for seg in doc["document"]:
        words, start = seg["words"], 0
        while start < len(words):
            end = min(len(words), start + max(1, round(rng.expovariate(0.1))))
            x0, y0, x1, y1 = union([w["box"] for w in words[start:end]])
            a = math.radians(rng.uniform(-5, 5))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            hw = ((x1 - x0) * abs(math.cos(a)) + (y1 - y0) * abs(math.sin(a))) / 2
            hh = ((x1 - x0) * abs(math.sin(a)) + (y1 - y0) * abs(math.cos(a))) / 2
            b = [c + rng.gauss(0, rng.uniform(5, 20)) for c in (cx - hw, cy - hh, cx + hw, cy + hh)]
            b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
            out += [list(b) for _ in range(end - start)]
            start = end
    return out


def ocr_view(doc, rng=None, engine="ocr"):
    if engine not in doc.get("ocr_boxes", {}):
        raise ValueError(f"{doc['uid']}: no {engine} boxes, see scripts/make_ocr_boxes.py")
    return [list(b) for b in doc["ocr_boxes"][engine]]


def group_view(doc, rng=None, engine="ocr"):
    words, groups = word_view(doc), {}
    for i, b in enumerate(ocr_view(doc, engine=engine)):
        groups.setdefault(tuple(b), []).append(i)
    out = [None] * len(words)
    for g in groups.values():
        box = union([words[i] for i in g])
        for i in g:
            out[i] = list(box)
    return out


def cut_view(doc, rng=None, engine="ocr", rate=0.3):
    """Each gap inside a box is cut, and each one between close neighbours on a line joined, with this rate."""
    rng = rng or random
    return recut_boxes(doc, engine, lambda i: rng.random() < rate)


def flip_view(doc, rng=None, engine="ocr"):
    """Boxes where the gaps before the words in doc["flip"] change, see kie/regroup.py."""
    return recut_boxes(doc, engine, lambda i: i in doc["flip"])


def probe_view(doc, rng=None, engine="ocr"):
    """Boxes that contradict the entities in doc["found"], word spans (a, b) predicted on the engine's boxes.

    Three views by doc["probe"]: 0 and 1 remove the box edge at every other entity border, where the
    neighbour is close enough to be joined; 2 puts an edge into the middle of every longer entity.
    The rest of the page keeps its boxes.
    """
    boxes, borders = ocr_view(doc, engine=engine), sorted({i for span in doc["found"] for i in span})
    if doc["probe"] < 2:
        flip = {i for i in borders[doc["probe"]::2] if 0 < i < len(boxes) and boxes[i - 1] != boxes[i]}
    else:
        middle = {(a + b) // 2 for a, b in doc["found"] if b - a > 1}
        flip = {i for i in middle if boxes[i - 1] == boxes[i]}
    return recut_boxes(doc, engine, lambda i: i in flip)


def recut_boxes(doc, engine, flip):
    """Engine boxes where the gap before word i changes (cut or joined) if flip(i)."""
    words, out, start = word_view(doc), [], 0
    boxes = _BUILDERS[engine](doc)  # an engine, or the annotated segments, or single words
    for i in range(1, len(words) + 1):
        if i < len(words):
            a, b = words[i - 1], words[i]
            height = max(1, min(a[3] - a[1], b[3] - b[1]))
            near = min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * height and -height <= b[0] - a[2] <= 3 * height
            cut = boxes[i - 1] != boxes[i]
            if (near or not cut) and flip(i):
                cut = not cut
        if i == len(words) or cut:
            same = all(boxes[k] == boxes[start] for k in range(start, i))
            whole = same and sum(b == boxes[start] for b in boxes) == i - start
            out += [list(boxes[start] if whole else union(words[start:i])) for _ in range(i - start)]
            start = i
    return out


def channel_view(doc, rng=None):
    if "channel" not in doc:
        raise ValueError("fit kie.channel.Channel on the training pages first")
    return doc["channel"].sample(word_view(doc), rng)


def split_view(doc, rng=None):
    """Same cuts as noisy_view."""
    rng, out = rng or random, []
    for seg in doc["document"]:
        words, start = seg["words"], 0
        while start < len(words):
            end = min(len(words), start + max(1, round(rng.expovariate(0.1))))
            box = union([w["box"] for w in words[start:end]])
            out += [list(box) for _ in range(end - start)]
            start = end
    return out


def jitter_view(doc, rng=None):
    """Same shifts as noisy_view, on whole segments."""
    rng, out = rng or random, []
    for seg in doc["document"]:
        b = [c + rng.gauss(0, rng.uniform(5, 20)) for c in seg["box"]]
        b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
        out += [list(b) for _ in seg["words"]]
    return out


def merge_view(doc, rng=None, rate=0.5):
    """Under-segmentation: a boundary between close neighbours vanishes with this rate."""
    rng = rng or random
    return _regroup(doc, [cut and not (can_merge and rng.random() < rate) for _, cut, can_merge in _gaps(doc)])


def _gaps(doc):
    """One entry per pair of consecutive words: (kind, has_boundary, can_merge).

    kind is "inside" an entity, "edge" of an entity, or "outside" any entity.
    can_merge is true for a segment boundary between close neighbours: next to
    each other on a line, or stacked with less than one line height between them.
    """
    words = [(w, seg) for seg in doc["document"] for w in seg["words"]]
    entity = {i: n for n, e in enumerate(doc["label_entities"]) for i in e["word_idx"]}
    out = []
    for (a, sa), (b, sb) in zip(words, words[1:]):
        ea, eb = entity.get(a["id"]), entity.get(b["id"])
        kind = "edge" if ea != eb else "outside" if ea is None else "inside"
        cut = sa is not sb
        A, B = sa["box"], sb["box"]
        height = max(1, min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]))
        dx = max(A[0], B[0]) - min(A[2], B[2])  # negative when the ranges overlap
        dy = max(A[1], B[1]) - min(A[3], B[3])
        close = (dy < 0 and dx <= 3 * height) or (dx < 0 and dy <= height)
        out.append((kind, cut, cut and close))
    return out


def recut(doc, rng, use_labels, rate=BOUNDARY_RATE):
    """New boundary flag for every gap between consecutive words."""
    gaps = _gaps(doc)
    cuts = []
    for kind, cut, can_merge in gaps:
        if kind == "inside":
            wanted = rng.random() < rate
            cuts.append(wanted if can_merge or not cut else True)
        elif kind == "edge" and can_merge:
            cuts.append(rng.random() < rate)
        else:
            cuts.append(cut)
    if use_labels:
        return cuts
    splits = sum(new and not old for new, (_, old, _) in zip(cuts, gaps))
    merges = sum(old and not new for new, (_, old, _) in zip(cuts, gaps))
    cuts = [old for _, old, _ in gaps]
    for i in rng.sample([i for i, g in enumerate(gaps) if not g[1]], splits):
        cuts[i] = True
    for i in rng.sample([i for i, g in enumerate(gaps) if g[2]], merges):
        cuts[i] = False
    return cuts


def _regroup(doc, cuts):
    boxes, out, start = word_view(doc), [], 0
    for i in range(1, len(boxes) + 1):
        if i == len(boxes) or cuts[i - 1]:
            box = union(boxes[start:i])
            out += [list(box) for _ in range(i - start)]
            start = i
    return out


def boundary_view(doc, rng=None):
    """Uses entity labels, so it must never be used to build test inputs."""
    return _regroup(doc, recut(doc, rng or random, True))


def random_boundary_view(doc, rng=None):
    return _regroup(doc, recut(doc, rng or random, False))


_BUILDERS = {"segment": segment_view, "word": word_view, "line": line_view, "noisy": noisy_view,
             "ocr_group": group_view, "paddle_group": partial(group_view, engine="paddle"),
             "ocr": ocr_view, "paddle": partial(ocr_view, engine="paddle"),
             "easyocr": partial(ocr_view, engine="easyocr"), "doctr": partial(ocr_view, engine="doctr"),
             "ocr_word": partial(ocr_view, engine="ocr_word"), "paddle_word": partial(ocr_view, engine="paddle_word"),
             "doctr_word": partial(ocr_view, engine="doctr_word"),
             "ocr_probe": probe_view, "ocr_drop": ocr_view, "ocr_drop20": ocr_view, "ocr_drop30": ocr_view, "ocr_cut": cut_view, "paddle_cut": partial(cut_view, engine="paddle"), "doctr_cut": partial(cut_view, engine="doctr"),
             "segment_cut": partial(cut_view, engine="segment"), "word_cut": partial(cut_view, engine="word"),
              "channel": channel_view, "split": split_view, "jitter": jitter_view, "merge": merge_view,
             "boundary": boundary_view, "random_boundary": random_boundary_view}


_BUILDERS.update({name: partial(cut_view, engine=name.split("_")[0], rate=int(name[-2:]) / 100) for name in CUT_RATES})
_BUILDERS.update({name: partial(flip_view, engine=name.split("_")[0]) for name in FLIPS})


# a pool is the boxes of its base view to everything that asks for one box per word, see groupings()
_BUILDERS.update({name: _BUILDERS[name.split("_")[1]] for name in POOLS})


def groupings(name):
    """The views whose boxes a word gets at the same time: one, or for a pool the base view and its random recuts.

    pair_v is the control without uncertainty: v and the box of the word itself; pairc_v cuts v, for training."""
    if name not in POOLS:
        return [name]
    kind, base = name.split("_")
    if kind.startswith("pair"):
        return [base + "_cut" * (kind == "pairc"), "word"]
    return [base] + [f"{base}_cut"] * (int(kind[4:]) - 1)


def build_view(doc, name, rng=None):
    """Boxes for all words, scaled to 0..1000 and clipped to the page."""
    w, h = doc["img"]["width"], doc["img"]["height"]
    scaled = []
    for b in _BUILDERS[name](doc, rng):
        b = [b[0] * 1000 / w, b[1] * 1000 / h, b[2] * 1000 / w, b[3] * 1000 / h]
        scaled.append([max(0, min(1000, round(v))) for v in b])
    return scaled
