"""E3: Isolate row association, using CORD v2 group IDs only for scoring."""
from collections import Counter
import json
import os
from pathlib import Path

from common import PUBLIC, rank_key, sha256, write_csv
import pyarrow as pa
from receipt_evidence import union
from receipt_rows import paired_rows, rightmost_price

N_CORD = 30


def cord_path():
    if os.environ.get("CORD_VALIDATION"):
        return Path(os.environ["CORD_VALIDATION"])
    default = PUBLIC / "hf/naver-clova-ix___cord-v2/default/0.0.0"
    files = sorted(default.glob("*/cord-v2-validation.arrow"))
    if len(files) != 1:
        raise FileNotFoundError("Set CORD_VALIDATION to the cached CORD v2 validation Arrow file.")
    return files[0]


def examples():
    path = cord_path()
    with pa.memory_map(str(path), "r") as source:
        texts = pa.ipc.open_stream(source).read_all()["ground_truth"].to_pylist()
    eligible = []
    for text in texts:
        page = json.loads(text)
        if page["meta"]["split"] not in ("valid", "validation"):
            raise ValueError("Expected only the CORD validation split")
        pairs = []
        for target in ("menu.nm", "menu.price"):
            spans = []
            for line in page["valid_line"]:
                if line["category"] != target:
                    continue
                quads = [w["quad"] for w in line["words"] if not w.get("is_key")]
                if not quads:
                    continue
                boxes = []
                for q in quads:
                    xs, ys = ([q[f"{axis}{i}"] for i in range(1, 5)] for axis in "xy")
                    boxes.append([min(xs), min(ys), max(xs), max(ys)])
                spans.append((line["group_id"], union(boxes)))
            pairs.append(sorted(spans, key=lambda s: (s[1][1] + s[1][3], s[1][0])))
        # A multi-item page with unique, unambiguous gold links before the deletion.
        a, b = (Counter(g for g, _ in spans) for spans in pairs)
        if len(a) >= 2 and a == b and set(a.values()) == {1} and None not in a:
            eligible.append((page["meta"]["image_id"], *pairs))
    eligible.sort(key=lambda p: rank_key(f"cord:{p[0]}"))
    if len(eligible) < N_CORD:
        raise ValueError("Too few eligible multi-item CORD validation receipts")
    return eligible[:N_CORD], len(eligible), len(texts)


def associations(name_boxes, price_boxes, method):
    """Both methods get only box coordinates, without group IDs or amount text."""
    if method == "order":
        return [i if i < len(price_boxes) else None for i in range(len(name_boxes))]
    names = [{"box": b} for b in name_boxes]
    prices = [{"box": b, "label": "LINE_AMOUNT"} for b in price_boxes]
    rows = paired_rows(names, prices)
    return [rightmost_price(n, row, prices) for n, row in zip(names, rows)]


def score_page(page, names, amounts, condition, method, hidden):
    visible = [pair for i, pair in enumerate(amounts) if i != hidden]
    guesses = associations([b for _, b in names], [b for _, b in visible], method)
    used = [i for i in guesses if i is not None]
    if len(used) != len(set(used)):
        raise ValueError("A price was assigned more than once")
    for (group, _), j in zip(names, guesses):
        price_group = visible[j][0] if j is not None else None
        yield dict(page=page, condition=condition, method=method, hidden_index=hidden,
                   name_group=group, price_group=price_group,
                   missing=int(hidden is not None and amounts[hidden][0] == group),
                   paired=int(j is not None), correct=int(price_group == group))


def run(out):
    pages, eligible, total = examples()
    rows = []
    metrics = {}
    for condition in ("intact", "first_price_hidden", "each_price_hidden_once"):
        metrics[condition] = {}
        for method in ("order", "geometry"):
            events = []
            for page, names, amounts in pages:
                positions = {"intact": [None], "first_price_hidden": [0],
                             "each_price_hidden_once": range(len(amounts))}[condition]
                for hidden in positions:
                    events.extend(score_page(page, names, amounts, condition, method, hidden))
            rows += events
            hits = sum(e["correct"] for e in events)
            matched = sum(e["paired"] for e in events)
            available = sum(1 - e["missing"] for e in events)
            metrics[condition][method] = dict(
                names=len(events), visible_prices=available, correct=hits, wrong=matched-hits,
                abstained=len(events)-matched, precision=hits/matched if matched else None,
                visible_recall=hits/available, masked_left_blank=sum(
                    e["missing"] and not e["paired"] for e in events
                ),
            )
    write_csv(out / "price_links.csv", rows)
    return dict(pages=len(pages), eligible=eligible, scanned=total,
                validation_sha256=sha256(cord_path()), **metrics)
