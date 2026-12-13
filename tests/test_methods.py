"""Small constructed counterexamples for the experimental controls."""
import numpy as np
import pytest

from common import cluster_delta
from category_check import check_probabilities, coverage, omit_store
from layout_check import features
from ocr_check import canonical, region_texts
from pairing_check import associations, score_page


def test_normalization_preserves_price_evidence():
    assert canonical("Whole-Milk", "item") == canonical("WHOLE MILK", "item")
    assert canonical("$ 3.49", "price") == "3.49"
    for s in ("349", "-3.49", "3,49", "3.49F"):
        assert canonical("3.49", "price") != canonical(s, "price")


def test_one_ocr_word_used_at_most_once():
    units = [dict(box=[0, 0, 45, 10], line_id=0, word_index=0, text="x")]
    boxes = [[0, 0, 480, 100], [0, 0, 460, 100]]
    assert region_texts(boxes, units, (100, 100)) == {0: "x"}
    assert region_texts([[800, 800, 950, 900]], units, (100, 100)) == {}


def test_ignored_fields_are_not_negative_examples():
    doc = dict(id="wild:A", words=["ignored", "key", "milk"], boxes=[[1, 2, 5, 8]] * 3,
               labels=[-100, 0, 3], region_ids=[0, 1, 2])
    terms, _, targets, _ = features([doc])
    assert terms == ["key", "milk"]
    assert list(targets) == [0, 3]


def test_no_price_borrowed_from_a_later_isolated_row():
    names = [(7, [0, 10, 40, 20]), (3, [0, 50, 40, 60])]
    prices = [(7, [90, 10, 99, 20]), (3, [90, 50, 99, 60])]
    rows = list(score_page(1, names, prices, "masked", "geometry", 0))
    assert rows[0]["missing"] and not rows[0]["paired"]
    assert rows[1]["correct"]
    assert associations([b for _, b in names], [], "geometry") == [None, None]


def test_merchant_ablation_does_not_change_the_original():
    row = dict(text="buns [SEP] cafe", item_text="buns", store="CAFE")
    assert omit_store([row])[0]["text"] == "buns"
    assert row["text"] == "buns [SEP] cafe"


def test_zero_acceptance_and_threshold_equality():
    y, p = np.array([1, 1]), np.array([1, 2])
    scores = np.array([.85, .84])
    assert coverage(y, p, scores, .85)["meets_target"]
    empty = coverage(y, p, scores, .9)
    assert empty["accuracy"] is None and empty["coverage"] == 0 and not empty["meets_target"]


def test_probability_check_rejects_nonfinite_values():
    with pytest.raises(ArithmeticError):
        check_probabilities(np.array([0]), np.array([[np.nan, 0.]]))


def test_bootstrap_keeps_receipts_together():
    # With both items always resampled together, the opposite changes cancel.
    result = cluster_delta(["A", "A"], [0, 1], [1, 0])
    assert result["delta_pp"] == 0 and result["ci95_pp"] == [0., 0.]
