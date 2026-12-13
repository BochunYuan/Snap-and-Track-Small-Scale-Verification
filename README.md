# Snap-and-Track · Small-scale verification

[中文说明](README.zh-CN.md) · [Detailed results in Chinese](RESULTS.md) · [Run record](results/run.json) · [Metrics](results/summary.json)

We ran six small experiments to check the feasibility and reliability of the two-stage receipt pipeline proposed for [Snap-and-Track](https://github.com/zxx3312/Snap-and-Track). The experiments use public data. They do not use the team's self-collected receipts, private test labels, or final model checkpoints.

**The strongest evidence was for layout and image quality.** Adding box coordinates helped a linear field tagger, and reducing image resolution made many item names unreadable. A separate stress test showed why a missing price can shift later entries to the wrong items. None of the small classifiers met both automatic acceptance targets at the tested thresholds.

![Four controlled comparisons across OCR, field tagging, price matching and classification](figures/pilot_results.png)

## What we checked

| Experiment | Control and outcome | Evidence |
| --- | --- | --- |
| 1. OCR resolution | On 24 WildReceipt images, PaddleOCR matched 166 of 208 item names at native resolution and 82 after halving both dimensions. | [Region predictions](results/ocr_regions.csv) |
| 2. Field tagging | With the same 120 training and 40 validation receipts, text-only logistic regression reached 78.2% field micro-F1. Adding box features raised it to 83.9%. LayoutLMv3 reached 78.8% after one epoch. | [Linear models](results/field_predictions.csv) · [LayoutLMv3](results/layoutlmv3_predictions.csv) |
| 3. Price matching | On 30 CORD receipts with all prices present, ordered matching recovered 104/104 links and geometry recovered 89/104. Hiding each price in turn reduced ordered matching to 191/382 visible links. Geometry recovered 324/382. | [Every trial](results/price_links.csv) |
| 4. Item classification | On 244 WildReceipt items with training draw 441, exact lookup achieved 30.7% accuracy, item-only TF-IDF 58.6%, v12 TF-IDF 55.3%, v12 SBERT 59.4%, and two-epoch DistilBERT 53.3%. | [Baselines](results/classification_scores.csv) · [DistilBERT](results/distilbert_predictions.csv) |
| 5. Confidence and review | SBERT at 0.50 accepted 50/244 items and got 48 right. This exceeds 90% accuracy but covers only 20.5%, below the 50% goal. The small DistilBERT accepted no items at 0.85. | [Baseline thresholds](results/review_thresholds.csv) · [DistilBERT thresholds](results/distilbert_thresholds.csv) |
| 6. OCR errors reaching the classifier | On 65 matched items, holding the location and store suffix fixed, DistilBERT got 29 right with curated names, 27 with native OCR, and 18 with reduced-resolution OCR. Missing names count as errors. | [Paired predictions](results/ocr_to_category.csv) |

**Scope.** The recorded CPU run took place on December 12, 2026 in Chicago. The field models use reference words and boxes. The price experiment uses annotated candidates. The classification experiment uses a 2,400-row training sample and the project's N01–N12 categories. Repeated price deletions on one receipt share the same layout. These component results do not measure end-to-end accuracy on phone photos. The repository preserves the actual configuration and predictions, including unfavorable results.

## Check the saved results

Run these commands at the root of a fresh clone. The seven checks in this file use only the tracked tables, scripts and hashes. They require neither models nor receipt images.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pytest scikit-learn
python -m pytest -q tests/test_results.py
```

## Reproduce the experiments

The recorded environment used Python 3.9.6 on macOS ARM64. [requirements.txt](requirements.txt) records the versions used. The preparation script requires Python 3.9 or later and `curl`. It downloads only public inputs and verifies the pinned files. Do not commit the generated data, caches or model directories.

```bash
python -m pip install -r requirements.txt
python tools/prepare.py sources    # Pinned team code and v12 splits
python -m pytest -q tests          # All 15 checks

python tools/prepare.py quick      # Add public data and MiniLM
./run.sh --quick                   # Field and classification baselines, pairing and review

python tools/prepare.py full       # Add public OCR, LayoutLMv3 and DistilBERT weights
./run.sh                           # All six experiments, including both short fine-tunes
```

Each run writes to a fresh directory under `runs/`. The recorded [results](results/) stay intact. To use existing local inputs, set `WILD_ROOT` to the WildReceipt folder, `CORD_VALIDATION` to the CORD v2 validation Arrow file, and `MINILM_DIR` to the local MiniLM model folder. The preparation script saves only the CORD validation annotations from the published Parquet file. Their Arrow container can differ in hash from the original cache, which also held images. The experiment reads only the annotations.

## Sources and attribution

- The [pinned team implementation](https://github.com/zxx3312/Snap-and-Track/tree/b2a9aec3d0864a037e54c87fb5b749595dc08b4c) supplies OCR conversion, field labels, receipt windows, geometric pairing and classification baselines. [Source hashes](upstream.lock.json) identify the exact files.
- [WildReceipt](https://mmocr.readthedocs.io/en/stable/user_guides/data_prepare/kie.html) samples come from the public training file, split by receipt according to v12. [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) supplies validation group IDs for scoring price links. The [v12 data card](https://github.com/zxx3312/Snap-and-Track/blob/b2a9aec3d0864a037e54c87fb5b749595dc08b4c/data/classification_v12/README.md) describes the category data, including Open Food Facts and lxe, and the applicable source licenses.
- Public model inputs come from [PaddleOCR](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det), its [English recognizer](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec), [LayoutLMv3](https://huggingface.co/microsoft/layoutlmv3-base), [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The local run used PaddleOCR 3.7.0 with the project's v5 detector and recognizer. The team environment pins PaddleOCR 3.3.2.
