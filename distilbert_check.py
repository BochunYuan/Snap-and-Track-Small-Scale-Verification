"""E4–E6: Small CPU fine-tune from public weights and a controlled OCR substitution."""
import csv
import math

from common import ROOT, SEEDS, cluster_delta, rank_key, receipt_id, write_csv
from category_check import THRESHOLDS, coverage, fit_rows
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from train_item_classifier import CONFIG, collate, metrics

BASE = ROOT / "models/distilbert-base-uncased"
EPOCHS = 2


def batches(rows, tokenizer, shuffle=False):
    inputs = tokenizer([r["text"] for r in rows], padding="max_length", truncation=True,
                       max_length=CONFIG["max_length"], return_tensors="pt")
    sample = [dict(input_ids=inputs["input_ids"][i], attention_mask=inputs["attention_mask"][i],
                   labels=torch.tensor(r["label"])) for i, r in enumerate(rows)]
    return DataLoader(sample, batch_size=CONFIG["batch_size"], shuffle=shuffle, collate_fn=collate)


@torch.inference_mode()
def probabilities(model, batches_):
    model.eval()
    probs = torch.cat([model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
                       for b in batches_]).softmax(1).numpy()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1):
        raise ArithmeticError("Invalid DistilBERT probabilities")
    return probs


def substitute(out, valid, model, tokenizer, pred):
    """Fix the item location and the v12 merchant suffix. Missing OCR counts as failure."""
    with (out / "ocr_regions.csv").open(encoding="utf-8-sig") as stream:
        regions = {(r["receipt"], int(r["region"])): r for r in csv.DictReader(stream)
                   if r["field"] == "item"}
    pairs, reference, groups = [], [], []
    for r, p in zip(valid, pred):
        if r["source"] != "wildreceipt":
            continue
        key = (rank_key(receipt_id(r))[:12], int(r["origin"].rsplit("#", 1)[1]))
        if key not in regions:
            continue
        if not r["text"].startswith(r["item_text"]):
            raise ValueError("Unexpected v12 input")
        pairs.append((r, regions[key]))
        reference.append(int(p))
        groups.append(key[0])
    y = np.array([r["label"] for r, _ in pairs])
    outputs = {"v12": np.asarray(reference)}
    for view in ("native", "half"):
        inputs, indices = [], []
        for i, (row, ocr) in enumerate(pairs):
            if ocr[view].strip():
                suffix = row["text"][len(row["item_text"]):]
                inputs.append(dict(row, text=ocr[view] + suffix))
                indices.append(i)
        outputs[view] = np.full(len(y), -1)
        if inputs:
            outputs[view][indices] = probabilities(model, batches(inputs, tokenizer)).argmax(1)
    rows = [dict(validation_index=row["index"], receipt=ocr["receipt"], region=ocr["region"],
                 gold=row["category_id"], **{k: f"N{v[i]+1:02d}" if v[i] >= 0 else ""
                                             for k, v in outputs.items()})
            for i, (row, ocr) in enumerate(pairs)]
    write_csv(out / "ocr_to_category.csv", rows)
    result = {k: {"correct": int(sum(v == y)), "missing": int(sum(v < 0)), "n": len(y)}
              for k, v in outputs.items()}
    result["half_minus_native"] = cluster_delta(groups, outputs["native"] == y, outputs["half"] == y)
    return result


def run(out, data):
    seed = SEEDS[0]
    train, weights = fit_rows(data, seed)
    valid = data["validation"]
    real = np.asarray([r["source"] == "wildreceipt" for r in valid])
    y = np.asarray([r["label"] for r in valid])
    torch.set_num_threads(4)
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    names = [f"N{i:02d}" for i in range(1, 13)]
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, local_files_only=True, use_safetensors=True, num_labels=12,
        id2label=dict(enumerate(names)), label2id={v: i for i, v in enumerate(names)})
    loader = batches(train, tokenizer, shuffle=True)
    held_out = batches(valid, tokenizer)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32), reduction="sum")
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim > 1],
                                  weight_decay=CONFIG["weight_decay"]),
                             dict(params=[p for p in model.parameters() if p.ndim == 1], weight_decay=0.)],
                            lr=CONFIG["learning_rate"])
    accum = CONFIG["accumulation"]
    steps = math.ceil(len(loader) / accum) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, round(CONFIG["warmup_fraction"] * steps), steps)
    history, predictions = [], []
    for epoch in range(EPOCHS + 1):
        if epoch:
            model.train()
            total, n = 0., 0
            for i, batch in enumerate(loader, 1):
                labels = batch.pop("labels")
                loss = criterion(model(**batch).logits, labels)
                if not torch.isfinite(loss):
                    raise ArithmeticError("Invalid training loss")
                loss.backward()
                total += loss.item()
                n += len(labels)
                if i % accum == 0 or i == len(loader):
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.div_(n)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip"],
                                                   error_if_nonfinite=True)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    n = 0
                if i % 50 == 0:
                    print(f"  DistilBERT epoch {epoch}, batch {i}/{len(loader)}", flush=True)
        probs = probabilities(model, held_out)
        pred, conf = probs.argmax(1), probs.max(1)
        history.append(dict(epoch=epoch, train_loss=total / len(train) if epoch else None,
                            receipt=metrics(y[real], pred[real]), catalog=metrics(y[~real], pred[~real])))
        print(" ", history[-1], flush=True)
        for r, p, c in zip(valid, pred, conf):
            predictions.append(dict(epoch=epoch, validation_index=r["index"], source=r["source"],
                                    truth=r["category_id"], prediction=names[p], confidence=float(c)))
    write_csv(out / "distilbert_predictions.csv", predictions)
    thresholds = [coverage(y[real], pred[real], conf[real], cutoff) for cutoff in THRESHOLDS]
    write_csv(out / "distilbert_thresholds.csv", thresholds)
    # Use the last epoch as fixed in advance, without selecting on the validation set.
    return dict(seed=seed, train_size=len(train), optimizer_steps=steps, epochs=EPOCHS,
                history=history, review=thresholds, bridge=substitute(out, valid, model, tokenizer, pred))
