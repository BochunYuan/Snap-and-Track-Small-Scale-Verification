"""Shared inputs and receipt-level statistics for the local Snap-and-Track pilots."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
V12 = UPSTREAM / "data" / "classification_v12"
PUBLIC = ROOT.parent / "snap-and-track" / "data" / "public"
WILD = Path(os.environ.get("WILD_ROOT", PUBLIC / "wildreceipt"))
SEEDS = (441, 442, 443)
N_BOOT = 2000
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM = Path(os.environ.get(
    "MINILM_DIR", Path.home() / ".cache/huggingface/hub" /
    "models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / MINILM_REV
))

# Keep generated caches local. No online fallback or writes to the adjacent project.
sys.dont_write_bytecode = True
os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
    MPLCONFIGDIR=str(ROOT / ".cache/mpl"), PADDLE_PDX_CACHE_HOME=str(ROOT / ".cache/paddle"),
    TOKENIZERS_PARALLELISM="false", VECLIB_MAXIMUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
)
sys.path[:0] = [str(UPSTREAM / "src"), str(UPSTREAM / "scripts/classification")]

import numpy as np  # noqa: E402


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No observations for {path.name}")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank_key(value, seed=441):
    return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()


def check_assets(full=False):
    """Verify Git blobs and public model files before importing any upstream code."""
    lock = read_json(ROOT / "upstream.lock.json")
    for name, expected in lock["files"].items():
        data = (UPSTREAM / name).read_bytes()
        actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if actual != expected:
            raise ValueError(f"Snapshot hash mismatch: {name}")
    for model in (("paddle", "layoutlmv3", "distilbert") if full else ()):
        for name, spec in read_json(ROOT / f"{model}.lock.json").items():
            if sha256(ROOT / name) != spec["sha256"]:
                raise ValueError(f"Model hash mismatch: {name}")
    if sha256(MINILM / "model.safetensors") != "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db":
        raise ValueError("Unexpected all-MiniLM-L6-v2 weights")
    return lock["commit"]


def load_data():
    import train_baselines as base

    if not __debug__:
        raise RuntimeError("Run without -O so the repository's split checks are active.")
    rows, labels = base.load_v2_splits(V12)  # also works with the N01–N12 manifest
    if labels != [f"N{i:02d}" for i in range(1, 13)]:
        raise ValueError("Unexpected category scheme")
    if not (WILD / "train.txt").is_file():
        raise FileNotFoundError("Set WILD_ROOT to a WildReceipt directory with train.txt and image_files/")
    with (WILD / "train.txt").open(encoding="utf8") as stream:
        wild = {r["file_name"]: r for r in map(json.loads, stream)}
    classes = {}
    for line in (WILD / "class_list.txt").read_text(encoding="utf8").splitlines():
        key, value = line.split()
        classes[int(key)] = value
    # Restrict both sides of the WildReceipt comparison to the local public train.txt.
    # The v12 split (by receipt) stays authoritative within this intersection.
    selected, ids = {}, {}
    for split, samples in rows.items():
        selected[split] = [
            dict(r, index=i) for i, r in enumerate(samples)
            if r["source"] != "wildreceipt" or receipt_id(r) in wild
        ]
        ids[split] = sorted({receipt_id(r) for r in selected[split] if r["source"] == "wildreceipt"},
                            key=rank_key)
    if set(ids["train"]) & set(ids["validation"]):
        raise ValueError("A WildReceipt image appears on both sides.")
    origins = [{r["origin"] for r in split} for split in selected.values()]
    if origins[0] & origins[1]:
        raise ValueError("A source row appears on both sides.")
    if len(ids["train"]) < 120 or len(ids["validation"]) < 40:
        raise ValueError("Insufficient matched public receipts")
    return wild, classes, selected, ids


def receipt_id(row):
    return row["origin"].split("#", 1)[0]


def cluster_delta(groups, before, after):
    """Percentage-point delta with a paired percentile bootstrap over entire receipts."""
    group, inv = np.unique(groups, return_inverse=True)
    diff = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if not len(group) or len(diff) != len(groups):
        raise ValueError("Expected paired nonempty observations")
    sums = np.bincount(inv, weights=diff)
    sizes = np.bincount(inv)
    draw = np.random.default_rng(SEEDS[0]).integers(len(group), size=(N_BOOT, len(group)))
    sample = 100 * sums[draw].sum(1) / sizes[draw].sum(1)
    return {"delta_pp": float(100 * diff.mean()), "ci95_pp": np.percentile(sample, [2.5, 97.5]).tolist(),
            "clusters": len(group), "rows": len(diff)}
