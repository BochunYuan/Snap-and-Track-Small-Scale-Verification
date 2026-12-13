"""E2: Does location add signal beyond text when reading the public annotations?"""
from common import WILD, rank_key, write_csv
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

import receipt_layoutlmv3 as layout

N_TRAIN, N_VALID = 120, 40


def features(receipts):
    words, boxes, targets, keys = [], [], [], []
    for r in receipts:
        for text, box, y, region in zip(r["words"], r["boxes"], r["labels"], r["region_ids"]):
            if y == -100:
                continue
            x0, y0, x1, y1 = box
            words.append(text)
            boxes.append([(x0+x1)/2000, (y0+y1)/2000, (x1-x0)/1000, (y1-y0)/1000])
            targets.append(y)
            keys.append((rank_key(r["id"][5:])[:12], region))
    return words, np.asarray(boxes), np.asarray(targets), keys


def run(out, wild, classes, ids):
    train, valid = [
        [layout.convert_wild(wild[f], classes, WILD) for f in ids[s][:count]]
        for s, count in [("train", N_TRAIN), ("validation", N_VALID)]
    ]
    a, coords_a, y, _ = features(train)
    b, coords_b, ref, keys = features(valid)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    x, z = vec.fit_transform(a), vec.transform(b)
    scaler = StandardScaler().fit(coords_a)
    outcomes = {}
    predictions = {}
    for label in ("text", "text_layout"):
        train_x, val_x = x, z
        if label == "text_layout":
            train_x = hstack((x, scaler.transform(coords_a)), format="csr")
            val_x = hstack((z, scaler.transform(coords_b)), format="csr")
        model = LogisticRegression(C=1, max_iter=1000, random_state=441)
        model.fit(train_x, y)
        pred = predictions[label] = model.predict(val_x)
        scores = layout.tagging_metrics(pred, ref)
        field_scores = {}
        for i in sorted(set(ref) | set(pred)):
            p, r, f, n = precision_recall_fscore_support(ref, pred, labels=[i], zero_division=0)
            field_scores[layout.ID2LABEL[i]] = dict(precision=float(p[0]), recall=float(r[0]),
                                                    f1=float(f[0]), n=int(n[0]))
        outcomes[label] = dict(**scores, per_field=field_scores)
    # No merchant addresses, payment details, or other OCR strings in this export.
    rows = [dict(receipt=key, region=region, truth=layout.ID2LABEL[ref[i]],
                 **{method: layout.ID2LABEL[p[i]] for method, p in predictions.items()})
            for i, (key, region) in enumerate(keys)]
    write_csv(out / "field_predictions.csv", rows)
    return dict(train_receipts=N_TRAIN, validation_receipts=N_VALID, train_words=len(y),
                validation_words=len(ref), ignored_validation_words=sum(len(r["words"]) for r in valid) - len(ref),
                delta_micro_f1_pp=100 * (outcomes["text_layout"]["field_micro_f1"] -
                                         outcomes["text"]["field_micro_f1"]), **outcomes)
