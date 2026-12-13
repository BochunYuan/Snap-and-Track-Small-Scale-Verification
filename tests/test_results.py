"""Recompute headline numbers from the full run's independent row-level exports."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def summary():
    return json.loads((OUT / "summary.json").read_text(encoding="utf8"))


def test_recorded_hashes():
    run = json.loads((OUT / "run.json").read_text(encoding="utf8"))
    for folder, section in [(ROOT, "script_hashes"), (ROOT, "lock_hashes"), (OUT, "artifacts")]:
        for filename, digest in run[section].items():
            assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == digest


def test_held_out_photos():
    sample = rows("wildreceipt_sample")
    assert Counter(r["split"] for r in sample) == {"train": 120, "validation": 40}
    assert len({r["sha256"] for r in sample}) == len(sample)
    ocr = {r["receipt"] for r in sample if r["used_in_ocr"] == "1"}
    assert len(ocr) == 24
    assert ocr <= {r["receipt"] for r in sample if r["split"] == "validation"}
    assert Counter(r["receipt"] for r in rows("ocr_pages")) == {k: 2 for k in ocr}


def test_ocr_exact_counts(summary):
    for kind, stats in summary["ocr"]["fields"].items():
        subset = [r for r in rows("ocr_regions") if r["field"] == kind]
        assert len(subset) == stats["rows"]
        for mode in ("native", "half"):
            assert sum(int(r[mode+"_exact"]) for r in subset) == stats[mode+"_correct"]


def test_both_field_models_scored_on_identical_words(summary):
    lr, lm = rows("field_predictions"), rows("layoutlmv3_predictions")
    def reference(part):
        return [(r["receipt"], r["region"], r["truth"]) for r in part]
    assert reference(lr) == reference(lm)
    assert len(lr) == summary["layout"]["validation_words"]
    for part, key, models in [(lr, "layout", ("text", "text_layout")),
                              (lm, "layoutlmv3", ("before", "after"))]:
        for model in models:
            correct_field = sum(r["truth"] == r[model] != "O" for r in part)
            count = sum((r["truth"] != "O") + (r[model] != "O") for r in part)
            assert 2 * correct_field / count == pytest.approx(summary[key][model]["field_micro_f1"])


def test_pairing_identity_and_no_reused_prices(summary):
    data = rows("price_links")
    for condition in ("intact", "first_price_hidden", "each_price_hidden_once"):
        for method in ("order", "geometry"):
            group = [r for r in data if r["condition"] == condition and r["method"] == method]
            pairs = [(r["page"], r["hidden_index"], r["price_group"]) for r in group if r["price_group"]]
            stats = summary["pairing"][condition][method]
            assert len(set(pairs)) == len(pairs)
            assert sum(r["name_group"] == r["price_group"] for r in group) == stats["correct"]
            assert len(pairs) == stats["correct"] + stats["wrong"]
            assert sum(r["missing"] == "1" and not r["price_group"] for r in group) == stats["masked_left_blank"]


def test_full_classification_draws(summary):
    from sklearn.metrics import f1_score
    predictions = rows("classification_predictions")
    for seed in summary["category"]["sampling_seeds"]:
        sample = [r["train_index"] for r in rows("classification_draws") if int(r["seed"]) == seed]
        assert len(set(sample)) == len(sample) == summary["category"]["train_size"]
    for row in rows("classification_scores"):
        source = "wildreceipt" if row["domain"] == "receipt" else "openfoodfacts"
        part = [p for p in predictions if (p["seed"], p["source"], p["model"]) ==
                (row["seed"], source, row["model"])]
        assert len(part) == int(row["samples"])
        acc = sum(p["truth"] == p["prediction"] for p in part) / len(part)
        macro = f1_score([p["truth"] for p in part], [p["prediction"] for p in part],
                         labels=[f"N{i:02d}" for i in range(1, 13)], average="macro", zero_division=0)
        assert acc == pytest.approx(float(row["accuracy"]))
        assert macro == pytest.approx(float(row["macro_f1"]))


def test_accepted_items_and_ocr_bridge(summary):
    d = summary["distilbert"]
    pred = [r for r in rows("distilbert_predictions") if r["source"] == "wildreceipt"
            and int(r["epoch"]) == d["epochs"]]
    for t in d["review"]:
        accepted = [r for r in pred if float(r["confidence"]) >= t["threshold"]]
        assert len(accepted) == t["accepted"]
        assert sum(r["truth"] == r["prediction"] for r in accepted) == t["correct"]
    bridge = rows("ocr_to_category")
    actual = {r["validation_index"]: r for r in pred}
    for row in bridge:
        assert actual[row["validation_index"]]["prediction"] == row["v12"]
        assert actual[row["validation_index"]]["truth"] == row["gold"]
    for mode in ("v12", "native", "half"):
        assert sum(r[mode] == r["gold"] for r in bridge) == d["bridge"][mode]["correct"]
        assert sum(not r[mode] for r in bridge) == d["bridge"][mode]["missing"]
