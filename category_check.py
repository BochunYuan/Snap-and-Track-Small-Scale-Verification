"""E4/E5: Downsampled v12 baselines, merchant ablation, and review coverage."""
from __future__ import annotations

from collections import Counter
import random
import warnings

from common import MINILM, SEEDS, cluster_delta, rank_key, sha256, write_csv
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import train_baselines as base

TRAIN_SIZE = 2400
THRESHOLDS = (0., .30, .50, .70, .85, .90)


def fit_rows(data, seed):
    rows = random.Random(seed).sample(data["train"], TRAIN_SIZE)
    counts = np.bincount([r["label"] for r in rows], minlength=12)
    if not np.all(counts):
        raise ValueError("Missing training classes")
    weights = np.power(counts, -0.5)
    return rows, weights / np.average(weights, weights=counts)


def omit_store(rows):
    return [dict(r, text=r["item_text"]) for r in rows]


def coverage(y, pred, scores, cutoff):
    mask = scores >= cutoff
    n = int(mask.sum())
    k = int(np.sum((pred == y) & mask))
    return dict(threshold=cutoff, accepted=n, correct=k, total=len(y),
                accuracy=k / n if n else None, coverage=n / len(y),
                meets_target=bool(n and k / n >= .9 and n / len(y) >= .5))


def check_probabilities(yhat, probs):
    if (not np.isfinite(probs).all() or probs.min() < 0 or probs.max() > 1
            or not np.allclose(probs.sum(axis=1), 1)
            or not np.array_equal(yhat, probs.argmax(axis=1))):
        raise ArithmeticError("Invalid probability matrix")


def sbert_predictions(model, train, valid):
    # Some macOS NumPy builds flag even finite BLAS products. Verify the fitted
    # head independently on each validation example using a non-BLAS contraction.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*encountered in matmul", RuntimeWarning, r"sklearn\..*")
        pred, probs = model.fit(train).predict(valid)
    matrix = model.encoder.encode([r["text"] for r in valid], show_progress_bar=False,
                                  normalize_embeddings=True)
    linear = np.einsum("ij,kj->ik", matrix, model.clf.coef_, optimize=False) + model.clf.intercept_
    np.testing.assert_allclose(probs, softmax(linear, axis=1), rtol=1e-5, atol=1e-7)
    return pred, probs


def evaluate(data, out):
    if not (MINILM / "model.safetensors").is_file():
        raise FileNotFoundError("Set MINILM_DIR to a local all-MiniLM-L6-v2 model directory.")
    import torch

    torch.set_num_threads(2)
    valid = data["validation"]
    y = np.array([r["label"] for r in valid])
    real = np.array([r["source"] == "wildreceipt" for r in valid])
    groups = [r["group"] for r in valid if r["source"] == "wildreceipt"]
    results, decisions, predictions, draws = [], [], [], []
    scores_by_model = {}
    sbert = None
    no_store_valid = omit_store(valid)
    for seed in SEEDS:
        train, weights = fit_rows(data, seed)
        draws.extend(dict(seed=seed, train_index=r["index"]) for r in train)
        # One draw shared by all arms. "v12" uses the repository's existing
        # noisy/partially suppressed store in text, never the uncorrupted store.
        print(f"  v12 training draw {seed}: {len(train)} items", flush=True)
        for name in ("lookup", "tfidf_item", "tfidf_v12", "sbert_v12"):
            if name == "lookup":
                model = base.LookupBaseline()
            elif name.startswith("tfidf"):
                model = base.TfidfLogRegBaseline(weights)
            else:
                if sbert is None:
                    sbert = base.SbertLogRegBaseline(weights, str(MINILM))
                # fit() reinitializes the logistic head (warm_start=False).
                sbert.sample_weights = weights
                model = sbert
            if name == "tfidf_item":
                pred, probs = model.fit(omit_store(train)).predict(no_store_valid)
            elif name == "sbert_v12":
                pred, probs = sbert_predictions(model, train, valid)
            else:
                pred, probs = model.fit(train).predict(valid)
            if probs is not None:
                check_probabilities(pred, probs)
            conf = probs.max(axis=1) if probs is not None else None
            scores_by_model.setdefault(name, []).append((pred[real] == y[real]).astype(float))
            for domain, use in (("receipt", real), ("catalog", ~real)):
                results.append(dict(seed=seed, model=name, domain=domain,
                                    **base.metrics(y[use], pred[use])))
            if conf is not None:
                for t in THRESHOLDS:
                    decisions.append(dict(seed=seed, model=name,
                                          **coverage(y[real], pred[real], conf[real], t)))
            for i, r in enumerate(valid):
                predictions.append(dict(seed=seed, model=name, validation_index=r["index"],
                                        group=rank_key(r["group"])[:12], source=r["source"],
                                        truth=r["category_id"], prediction=f"N{int(pred[i])+1:02d}",
                                        confidence=float(conf[i]) if conf is not None else None))

    write_csv(out / "classification_draws.csv", draws)
    write_csv(out / "classification_scores.csv", results)
    write_csv(out / "classification_predictions.csv", predictions)
    write_csv(out / "review_thresholds.csv", decisions)
    summary = {}
    for name in scores_by_model:
        summary[name] = {}
        for domain in ("receipt", "catalog"):
            part = [r for r in results if r["model"] == name and r["domain"] == domain]
            acc = [r["accuracy"] for r in part]
            summary[name][domain] = dict(n=part[0]["samples"], accuracy=float(np.mean(acc)),
                                          accuracy_range=[min(acc), max(acc)],
                                          macro_f1=float(np.mean([r["macro_f1"] for r in part])))
    mean_correct = {name: np.mean(values, axis=0) for name, values in scores_by_model.items()}
    effects = {f"{b}_minus_{a}": cluster_delta(groups, mean_correct[a], mean_correct[b]) for a, b in (
        ("lookup", "tfidf_item"), ("tfidf_item", "tfidf_v12"), ("tfidf_v12", "sbert_v12"))}
    return dict(train_size=TRAIN_SIZE, sampling_seeds=list(SEEDS), receipt_groups=len(set(groups)),
                receipt_classes=dict(sorted(Counter(r["category_id"] for r in valid
                                                    if r["source"] == "wildreceipt").items())),
                minilm_sha256=sha256(MINILM / "model.safetensors"),
                models=summary, paired_effects=effects,
                review=[r for r in decisions if r["threshold"] == .85])


def run(out, data):
    with threadpool_limits(limits=1, user_api="blas"):
        return evaluate(data, out)
