"""Boxes from a real OCR engine for the words of every page.

Tesseract reads the page image. Each annotated word takes the box of the OCR text
line that covers it best, or keeps its own box when no OCR word covers it. Text
and labels stay as annotated, so only the segment boxes come from the engine.

Usage: python scripts/make_ocr_boxes.py DATA_DIR OUT.json   (needs tesseract 5)
"""
import csv
import io
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kie.data import load_docs  # noqa: E402
from kie.views import union, word_view  # noqa: E402

SCALE = 2  # the scans are about 100 dpi, too small for the engine


def ocr_words(path, width, height):
    """[(line key, box in annotation units)]"""
    img = Image.open(path).convert("L")
    big = io.BytesIO()
    img.resize((img.width * SCALE, img.height * SCALE), Image.LANCZOS).save(big, "PNG")
    tsv = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"], input=big.getvalue(),
                         capture_output=True, check=True, env={"OMP_THREAD_LIMIT": "1", "PATH": "/usr/bin:/usr/local/bin"}).stdout.decode()
    sx, sy = width / (img.width * SCALE), height / (img.height * SCALE)
    out = []
    for r in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["level"] == "5" and r["text"].strip():
            x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
            out.append(((r["block_num"], r["par_num"], r["line_num"]), [x * sx, y * sy, (x + w) * sx, (y + h) * sy]))
    return out


def page_boxes(root, doc):
    words = ocr_words(root / doc["img"]["fname"], doc["img"]["width"], doc["img"]["height"])
    lines = defaultdict(list)
    for key, box in words:
        lines[key].append(box)
    out, missed = [], 0
    for b in word_view(doc):
        area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        cover = [(max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) / area, k) for k, o in words]
        best = max(cover, default=(0, None))
        if best[0] < 0.3:
            missed += 1
            out.append([round(v) for v in b])
        else:
            out.append([round(v) for v in union(lines[best[1]])])
    return doc["uid"], out, missed


def main():
    root = Path(sys.argv[1])
    docs = load_docs(root, "train") + load_docs(root, "val")
    with ThreadPoolExecutor(4) as pool:
        pages = list(pool.map(lambda d: page_boxes(root, d), docs))
    total = sum(len(b) for _, b, _ in pages)
    print(f"{len(pages)} pages, {total} words, {100 * sum(m for *_, m in pages) / total:.1f}% not covered by the engine")
    Path(sys.argv[2]).write_text(json.dumps({u: b for u, b, _ in pages}, separators=(",", ":")))


if __name__ == "__main__":
    main()
