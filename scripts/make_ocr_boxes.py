"""Boxes from a real OCR engine for the words of every page.

Tesseract reads the page image. Each annotated word takes the box of the OCR text
line that covers it best, or keeps its own box when no OCR word covers it. Text
and labels stay as annotated, so only the segment boxes come from the engine.

Usage: python scripts/make_ocr_boxes.py DATA_DIR OUT.json [tesseract | paddle | easyocr | doctr] [words]
With "words" every annotated word takes the engine's box of that word instead of its line. Engines
that only give lines have them split between the words they cover, in proportion to their length.
Needs tesseract 5, or `pip install rapidocr-onnxruntime` (PP-OCR text detector),
`pip install easyocr` (CRAFT) or `pip install python-doctr` (DBNet, with docTR's own grouping of
words into lines). Paddle and EasyOCR give line boxes, not word boxes.
"""
import csv
import io
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.data import load_docs  # noqa: E402
from kie.views import union, word_view  # noqa: E402



def scale_for(img):
    """FUNSD scans are about 100 dpi, too small for the engines; large photos are fine as they are."""
    return 2 if max(img.size) <= 1500 else 1


def ocr_words(path, width, height):
    """[(line key, box in annotation units)]"""
    img = Image.open(path).convert("L")
    big, k = io.BytesIO(), scale_for(img)
    img.resize((img.width * k, img.height * k), Image.LANCZOS).save(big, "PNG")
    tsv = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"], input=big.getvalue(),
                         capture_output=True, check=True, env={"OMP_THREAD_LIMIT": "1", "PATH": "/usr/bin:/usr/local/bin"}).stdout.decode()
    sx, sy = width / (img.width * k), height / (img.height * k)
    out = []
    for r in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["level"] == "5" and r["text"].strip():
            x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
            out.append(((r["block_num"], r["par_num"], r["line_num"]), [x * sx, y * sy, (x + w) * sx, (y + h) * sy]))
    return out


def detector(name):
    """Function from an RGB array to line boxes, or for docTR its whole predictor."""
    if name == "doctr":
        from doctr.models import ocr_predictor
        return ocr_predictor(pretrained=True)
    if name == "paddle":
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()
        quads = lambda img: [r[0] for r in engine(img, use_det=True, use_cls=False, use_rec=False)[0] or []]
        return lambda img: [union([tuple(p) * 2 for p in quad]) for quad in quads(img)]
    import easyocr
    engine = easyocr.Reader(["en"], gpu=False, recognizer=False, verbose=False)

    def lines(img):
        flat, free = engine.detect(img)
        return [[x0, y0, x1, y1] for x0, x1, y0, y1 in flat[0]] + [union([tuple(p) * 2 for p in quad]) for quad in free[0]]
    return lines


def doctr_words(path, width, height, model):
    """Same output as ocr_words."""
    img = Image.open(path).convert("RGB")
    k = scale_for(img)
    page = model([np.array(img.resize((img.width * k, img.height * k), Image.LANCZOS))]).pages[0]
    return [((b, l), [w.geometry[0][0] * width, w.geometry[0][1] * height, w.geometry[1][0] * width, w.geometry[1][1] * height])
            for b, block in enumerate(page.blocks) for l, line in enumerate(block.lines) for w in line.words]


def ocr_lines(path, width, height, detect):
    """Same output as ocr_words, with one box per line."""
    img = Image.open(path).convert("RGB")
    k = scale_for(img)
    big = np.array(img.resize((img.width * k, img.height * k), Image.LANCZOS))
    sx, sy = width / big.shape[1], height / big.shape[0]
    return [(i, [float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy]) for i, b in enumerate(detect(big))]


def share(b, o):
    """Overlap as a fraction of the smaller box."""
    area = lambda r: max(1, (r[2] - r[0]) * (r[3] - r[1]))
    return max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) / min(area(b), area(o))


def split_line(line, lengths):
    """Cut a line box into one box per word, a space counting as one character."""
    total, x, out = sum(lengths) + len(lengths) - 1, 0, []
    for n in lengths:
        at = lambda k: line[0] + (line[2] - line[0]) * k / total
        out.append([at(x), line[1], at(x + n), line[3]])
        x += n + 1
    return out


def page_boxes(root, doc, detect=None, per_word=False):
    read = ocr_words if detect is None else ocr_lines if detect.__class__.__name__ == "function" else doctr_words
    words = read(root / doc["img"]["fname"], doc["img"]["width"], doc["img"]["height"], *([detect] if detect else []))
    lines = defaultdict(list)
    for key, box in words:
        lines[key].append(box)
    own, out, missed, of_line = word_view(doc), [], 0, defaultdict(list)
    for i, b in enumerate(own):
        area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        cover = [(max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) / area, k) for k, o in words]
        best = max(cover, default=(0, None))
        if best[0] < 0.3:
            missed += 1
            out.append(b)
            continue
        of_line[best[1]].append(i)
        out.append(union([o for o in lines[best[1]] if share(b, o) >= 0.5] or lines[best[1]]) if per_word else union(lines[best[1]]))
    if per_word and read is ocr_lines:
        text = [w["text"] for seg in doc["document"] for w in seg["words"]]
        for key, group in of_line.items():
            group.sort(key=lambda i: own[i][0])
            for i, box in zip(group, split_line(lines[key][0], [max(1, len(text[i])) for i in group])):
                out[i] = box
    out = [[round(v) for v in b] for b in out]
    return doc["uid"], out, missed


def main():
    root = Path(sys.argv[1])
    docs = load_docs(root, "train") + load_docs(root, "val")
    engine = sys.argv[3] if len(sys.argv) > 3 else "tesseract"
    per_word = "words" in sys.argv[4:]
    if engine == "tesseract":
        with ThreadPoolExecutor(4) as pool:
            pages = list(pool.map(lambda d: page_boxes(root, d, None, per_word), docs))
    else:
        detect = detector(engine)
        pages = [page_boxes(root, d, detect, per_word) for d in docs]
    total = sum(len(b) for _, b, _ in pages)
    print(f"{len(pages)} pages, {total} words, {100 * sum(m for *_, m in pages) / total:.1f}% not covered by the engine")
    Path(sys.argv[2]).write_text(json.dumps({u: b for u, b, _ in pages}, separators=(",", ":")))


if __name__ == "__main__":
    main()
