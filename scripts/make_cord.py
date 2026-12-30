"""CORD v2 (CC BY 4.0) in the format that kie.data reads.

Usage: python scripts/make_cord.py PARQUET_DIR OUT_DIR   (needs pyarrow)
PARQUET_DIR holds the files of huggingface.co/datasets/naver-clova-ix/cord-v2.
As in LayoutLMv3, a segment is one annotated line and each line is one entity. The
validation pages are left out of data.val.txt, which holds the test pages; they go to
data.dev.txt.
"""
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def page(uid, row, img):
    lines, entities, n = [], [], 0
    for line in row["valid_line"]:
        words = []
        for w in line["words"]:
            q = w["quad"]
            xs, ys = [q[f"x{i}"] for i in range(1, 5)], [q[f"y{i}"] for i in range(1, 5)]
            if w["text"].strip():
                words.append({"id": n, "text": w["text"], "box": [min(xs), min(ys), max(xs), max(ys)]})
                n += 1
        if words:
            x0, y0, x1, y1 = zip(*[w["box"] for w in words])
            lines.append({"id": len(lines), "box": [min(x0), min(y0), max(x1), max(y1)], "words": words})
            entities.append({"entity_id": len(entities), "word_idx": [w["id"] for w in words], "label": line["category"]})
    return {"uid": uid, "img": {"fname": f"images/{uid}.jpg", "width": img.width, "height": img.height},
            "document": lines, "label_entities": entities}


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "jsons").mkdir(parents=True, exist_ok=True), (out / "images").mkdir(exist_ok=True)
    types = set()
    for split, name in (("train", "train"), ("validation", "dev"), ("test", "val")):
        names = []
        for f in sorted(src.glob(f"{split}-*.parquet")):
            for row in pq.read_table(f).to_pylist():
                img, uid = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"), f"cord_{split}_{len(names):04d}"
                d = page(uid, json.loads(row["ground_truth"]), img)
                img.save(out / d["img"]["fname"], quality=90)
                (out / "jsons" / f"{uid}.json").write_text(json.dumps(d))
                names.append(f"{uid}.json")
                if split == "train":
                    types |= {e["label"] for e in d["label_entities"]}
                else:
                    unseen = {e["label"] for e in d["label_entities"]} - types
                    if unseen:
                        print(f"{uid}: types not in the training pages: {sorted(unseen)}")
        (out / f"data.{name}.txt").write_text("\n".join(names) + "\n")
        print(split, len(names))
    (out / "labels.txt").write_text("\n".join(sorted(types)) + "\n")


if __name__ == "__main__":
    main()
