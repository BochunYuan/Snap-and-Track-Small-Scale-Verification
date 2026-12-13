"""E1: Measure the effect of half-resolution input on real public receipt regions."""
from collections import defaultdict
import unicodedata

from common import ROOT, WILD, cluster_delta, rank_key, write_csv
import numpy as np
from PIL import Image
from receipt_layoutlmv3 import WILD_MAP, normalize_box
from receipt_ocr import OCRConfig, adapt_paddle_result, create_paddle_engine

N_OCR = 24
TARGETS = {"ITEM_NAME": "item", "ITEM_PRICE_UNSPECIFIED": "price", "TOTAL": "total"}


def canonical(text, kind):
    text = unicodedata.normalize("NFKC", text).casefold()
    if kind == "item":
        return "".join(c for c in text if c.isalnum())
    # Never drop digits, decimal points, signs or suffixes from the price comparison.
    return "".join(text.split()).lstrip("$")


def region_texts(regions, units, size):
    """Assign a word once, by geometry alone, even when another box has matching text."""
    buckets = defaultdict(list)
    rects = np.array(regions, dtype=float)
    for unit in units:
        x0, y0, x1, y1 = normalize_box(unit["box"], *size)
        if x1 <= x0 or y1 <= y0:
            continue
        width = np.maximum(0, np.minimum(x1, rects[:, 2]) - np.maximum(x0, rects[:, 0]))
        height = np.maximum(0, np.minimum(y1, rects[:, 3]) - np.maximum(y0, rects[:, 1]))
        overlap = width * height / ((x1 - x0) * (y1 - y0))
        j = int(overlap.argmax())
        if overlap[j] >= 0.5:
            buckets[j].append((unit["line_id"], unit["word_index"], unit["text"]))
    return {j: " ".join(w[2] for w in sorted(items)) for j, items in buckets.items()}


def recognize(engine, image):
    bgr = np.asarray(image)[:, :, ::-1].copy()
    raw, = engine.predict(input=bgr, use_doc_orientation_classify=False,
                          use_doc_unwarping=False, use_textline_orientation=False,
                          return_word_box=True)
    return adapt_paddle_result(raw, image.size)


def run(out, wild, classes, ids):
    config = OCRConfig()
    engine = create_paddle_engine(OCRConfig(
        detection_model_dir=str(ROOT / "models" / config.detection_model),
        recognition_model_dir=str(ROOT / "models" / config.recognition_model),
    ))
    records, diagnostics = [], []
    for n, path in enumerate(ids["validation"][:N_OCR], 1):
        raw = wild[path]
        key = rank_key(path)[:12]
        # As in convert_wild(), WR labels refer to decoded pixels before EXIF rotation.
        with Image.open(WILD / path) as source:
            full = source.convert("RGB")
        boxes = [normalize_box(a["box"], *full.size) for a in raw["annotations"]]
        small = full.resize(tuple(max(1, v // 2) for v in full.size), Image.Resampling.LANCZOS)
        views = {}
        for name, image in [("native", full), ("half", small)]:
            ocr = recognize(engine, image)
            views[name] = region_texts(boxes, ocr["units"], image.size)
            diagnostics.append(dict(receipt=key, view=name, width=image.width, height=image.height,
                                    words=len(ocr["units"]), adjusted=ocr["adjusted_word_count"],
                                    rejected=len(ocr["rejected_words"]), review=ocr["needs_review"]))
        for j, ann in enumerate(raw["annotations"]):
            kind = TARGETS.get(WILD_MAP[classes[int(ann["label"])]])
            ref = ann["text"]
            if not kind or not canonical(ref, kind):
                continue
            row = dict(receipt=key, region=j, field=kind, reference=ref)
            for name, found in views.items():
                row[name] = found.get(j, "")
                row[name + "_exact"] = int(canonical(row[name], kind) == canonical(ref, kind))
            records.append(row)
        if n % 6 == 0:
            print(f"  OCR completed {n}/{N_OCR} receipt pairs", flush=True)
    write_csv(out / "ocr_regions.csv", records)
    write_csv(out / "ocr_pages.csv", diagnostics)
    result = {"pages": N_OCR, "fields": {}}
    for kind in TARGETS.values():
        part = [r for r in records if r["field"] == kind]
        a, b = ([r[name + "_exact"] for r in part] for name in ("native", "half"))
        result["fields"][kind] = dict(native_correct=sum(a), half_correct=sum(b),
                                      **cluster_delta([r["receipt"] for r in part], a, b))
    return result
