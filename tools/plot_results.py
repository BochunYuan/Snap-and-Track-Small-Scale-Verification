"""Draw the four controlled comparisons from a completed local run."""
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/mpl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY = "#122F40"
MUTED = "#486274"
TEAL = "#007C72"
AMBER = "#BB511F"
GRID = "#DEE7EB"
BLUE = "#44739B"


def title(ax, key, heading, detail):
    ax.text(0, 1.25, key, color=TEAL, fontsize=12, fontweight="bold", transform=ax.transAxes)
    ax.text(.073, 1.25, heading, color=NAVY, fontsize=13, fontweight="bold", transform=ax.transAxes)
    ax.text(0, 1.10, detail, color=MUTED, fontsize=10.3, transform=ax.transAxes)
    ax.set_xlim(-41, 118)
    ax.set_xticks([0, 25, 50, 75, 100], labels=["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="x", length=0, labelsize=9, colors=MUTED, pad=6)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def bars(ax, observations):
    ax.set_ylim(-.55, len(observations) - .45)
    for y, (label, rate, color) in enumerate(reversed(observations)):
        ax.text(-2.8, y, label, ha="right", va="center", color=NAVY, fontsize=10.4)
        ax.barh(y, 100*rate, color=color, height=.56)
        ax.text(100*rate+1.7, y, f"{rate:.1%}", va="center", color=color, fontsize=10.6,
                fontweight="bold")


def draw(folder):
    s = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    with (folder / "classification_scores.csv").open(encoding="utf-8-sig") as f:
        scores = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f)
                  if r["seed"] == "441" and r["domain"] == "receipt"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(15.3, 9.2))
    fig.subplots_adjust(left=.052, right=.968, top=.765, bottom=.14, hspace=.90, wspace=.16)
    fig.text(.052, .934, "SNAP-AND-TRACK    /    CS 441                                      PUBLIC VALIDATION",
             fontsize=10.3, color=TEAL, fontweight="bold")
    fig.text(.052, .865, "Small-scale receipt experiments", color=NAVY, fontsize=26, fontweight="bold")
    fig.text(.966, .87, "Component-level results   •   CPU pilot", color=MUTED, fontsize=11.5, ha="right")

    a, b, c, d = axes.flat
    title(a, "01", "Resolution and OCR", "Exact region matches on 24 WildReceipt images")
    items = s["ocr"]["fields"]
    bars(a, [(f"{k} · {v}", items[t][j + "_correct"] / items[t]["rows"], col)
             for t, k in [("item", "Name"), ("price", "Price"), ("total", "Total")]
             for j, v, col in [("native", "original", TEAL), ("half", "half", AMBER)]])
    title(b, "02", "Receipt field tagging", "Field micro-F1 on 1,219 labeled words from 40 receipts")
    bars(b, [("Text LR", s["layout"]["text"]["field_micro_f1"], BLUE),
             ("Text + boxes LR", s["layout"]["text_layout"]["field_micro_f1"], TEAL),
             ("LayoutLMv3¹", s["layoutlmv3"]["after"]["field_micro_f1"], NAVY)])
    title(c, "03", "Linking items to visible prices", "Correct links / visible prices on 30 CORD receipts")
    links = s["pairing"]
    bars(c, [(f"{k} · {v}", links[t][j]["visible_recall"], col)
             for t, k in [("intact", "Full"), ("each_price_hidden_once", "Gap")]
             for j, v, col in [("order", "order", BLUE), ("geometry", "boxes", TEAL)]])
    title(d, "04", "Item categorization", "Accuracy on 244 WildReceipt items with the same training draw")
    bars(d, [("Lookup", scores["lookup"], BLUE), ("TF-IDF · item", scores["tfidf_item"], BLUE),
             ("TF-IDF · v12", scores["tfidf_v12"], BLUE), ("SBERT · v12", scores["sbert_v12"], TEAL),
             ("DistilBERT²", s["distilbert"]["history"][-1]["receipt"]["accuracy"], NAVY)])
    fig.text(.052, .055, "¹ One epoch on 120 receipts with reference text and boxes.    "
             "² Two epochs on 2,400 items. All classifiers shown use draw 441.",
             color=MUTED, fontsize=10.2)
    fig.text(.052, .028, "Half-size images use 50% of the original width and height. Gap trials hide one price at a time. "
             "The v12 input includes a store name when provided.", color=MUTED, fontsize=10.2)
    dest = ROOT / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "pilot_results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
