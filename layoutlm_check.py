"""E2b: one short, fixed training pass of LayoutLMv3 from Microsoft's base checkpoint."""
import math
import random

from common import ROOT, WILD, rank_key, write_csv
from layout_check import N_TRAIN, N_VALID
import numpy as np
import torch
from transformers import (LayoutLMv3ForTokenClassification, LayoutLMv3ImageProcessor,
                          LayoutLMv3Processor, LayoutLMv3TokenizerFast,
                          get_linear_schedule_with_warmup, set_seed)

import receipt_layoutlmv3 as layout

BASE = ROOT / "models/layoutlmv3-base"
SEED = 42
ACCUM = 2


def batch(window):
    # Batch size one. Retain all words and trim only trailing padding.
    n = int(window["attention_mask"].sum())
    return {k: (v if k == "pixel_values" else v[:n]).unsqueeze(0) for k, v in window.items()}


@torch.inference_mode()
def evaluate(model, dataset):
    model.eval()
    predicted = np.zeros((len(dataset), 512), dtype=int)
    for i in range(len(dataset)):
        data = batch(dataset[i])
        data.pop("labels")
        scores = model(**data).logits[0]
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Invalid LayoutLMv3 prediction")
        predicted[i, :len(scores)] = scores.argmax(-1).numpy()
    by_receipt = layout.merge_window_predictions(dataset, predicted)
    flat = [p for page in by_receipt for p in page]
    actual = [label for r in dataset.records for label in r["labels"]]
    return layout.tagging_metrics(flat, actual), by_receipt


def run(out, wild, classes, ids):
    torch.set_num_threads(4)
    set_seed(SEED)
    processor = LayoutLMv3Processor(
        image_processor=LayoutLMv3ImageProcessor.from_pretrained(BASE, apply_ocr=False, local_files_only=True),
        tokenizer=LayoutLMv3TokenizerFast.from_pretrained(BASE, local_files_only=True),
    )
    train, valid = [
        layout.ReceiptWindows([layout.convert_wild(wild[f], classes, WILD) for f in ids[s][:count]],
                              processor, max_length=512, stride=128, training=s == "train")
        for s, count in [("train", N_TRAIN), ("validation", N_VALID)]
    ]
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE, num_labels=len(layout.LABELS), label2id=layout.LABEL2ID, id2label=layout.ID2LABEL,
        use_safetensors=True, local_files_only=True)
    before, pre = evaluate(model, valid)
    print("  LayoutLMv3 before training:", before, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    steps = math.ceil(len(train) / ACCUM)
    schedule = get_linear_schedule_with_warmup(optimizer, round(.1 * steps), steps)
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    losses = []
    model.train()
    for j in range(0, len(order), ACCUM):
        group = order[j:j + ACCUM]
        optimizer.zero_grad(set_to_none=True)
        for i in group:
            loss = model(**batch(train[i])).loss
            if not torch.isfinite(loss):
                raise ArithmeticError("Invalid LayoutLMv3 training loss")
            (loss / len(group)).backward()
            losses.append(dict(window=i, step=j//ACCUM+1, loss=loss.item()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if (j//ACCUM+1) % 10 == 0:
            print(f"  LayoutLMv3 step {j//ACCUM+1}/{steps}", flush=True)
    after, post = evaluate(model, valid)
    write_csv(out / "layoutlmv3_training.csv", losses)
    rows = []
    for doc, old, new in zip(valid.records, pre, post):
        for word, label in enumerate(doc["labels"]):
            if label != -100:
                rows.append(dict(receipt=rank_key(doc["id"][5:])[:12], word=word,
                                 region=doc["region_ids"][word], truth=layout.ID2LABEL[label],
                                 before=layout.ID2LABEL[old[word]], after=layout.ID2LABEL[new[word]]))
    write_csv(out / "layoutlmv3_predictions.csv", rows)
    return dict(train_receipts=N_TRAIN, validation_receipts=N_VALID, seed=SEED, epochs=1,
                train_windows=len(train), validation_windows=len(valid), optimizer_steps=steps,
                accumulation=ACCUM, before=before, after=after)
