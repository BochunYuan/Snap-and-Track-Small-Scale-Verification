"""Restore this experiment's pinned public inputs in a clean checkout."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
HF = "https://huggingface.co"
CORD_REV = "7f0115a4b758a71d6473b8d085751692da2fef98"
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CORD_TEXT_SHA = "6eac8303d92726a24c90718ed416f52751e2656475c163eb2ab0fc6e16430152"


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    print("Fetching", url, flush=True)
    subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "2",
                    "--connect-timeout", "30", "-o", str(path), url], check=True)


def fetch(path, url, expected, git=False):
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Invalid output path: {path}")
    if path.exists():
        if digest(path, git) != expected:
            raise ValueError(f"Existing file differs from lockfile: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        part = Path(temp) / "download"
        download(url, part)
        if digest(part, git) != expected:
            raise ValueError(f"Hash mismatch for {url}")
        part.rename(path)


def snapshot():
    lock = read_json("upstream.lock.json")
    root = "https://raw.githubusercontent.com/zxx3312/Snap-and-Track/" + lock["commit"]
    for rel, sha in lock["files"].items():
        fetch(ROOT / "upstream" / rel, f"{root}/{rel}", sha, git=True)


def models():
    repos = {"layoutlmv3-base": "microsoft", "distilbert-base-uncased": "distilbert",
             "PP-OCRv5_mobile_det": "PaddlePaddle", "en_PP-OCRv5_mobile_rec": "PaddlePaddle"}
    for name in ("paddle", "layoutlmv3", "distilbert"):
        for rel, spec in read_json(name + ".lock.json").items():
            _, model, filename = Path(rel).parts
            url = f"{HF}/{repos[model]}/{model}/resolve/{spec['revision']}/{filename}"
            fetch(ROOT / rel, url, spec["sha256"])


def wildreceipt():
    dest = CACHE / "wildreceipt"
    provenance = read_json("results/run.json")
    wanted = {"train.txt": provenance["wild_train_txt"], "class_list.txt": provenance["wild_classes"]}
    with (ROOT / "results/wildreceipt_sample.csv").open(encoding="utf-8-sig") as stream:
        wanted.update({r["file_name"]: r["sha256"] for r in csv.DictReader(stream)})
    if all((dest / f).is_file() and digest(dest / f) == h for f, h in wanted.items()):
        return
    with TemporaryDirectory(dir=CACHE) as temp:
        archive = Path(temp) / "wildreceipt.tar"
        download("https://download.openmmlab.com/mmocr/data/wildreceipt.tar", archive)
        with tarfile.open(archive) as entries:
            for member in entries:
                if not member.isfile():
                    continue
                rel = str(Path(member.name)).removeprefix("wildreceipt/")
                if rel not in wanted:
                    continue
                path = dest / rel
                if not path.resolve().is_relative_to(dest.resolve()):
                    raise ValueError(f"Invalid sample path: {rel}")
                data = entries.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != wanted[rel]:
                    raise ValueError(f"Unexpected WildReceipt file: {rel}")
                path.parent.mkdir(exist_ok=True, parents=True)
                if not path.exists():
                    path.write_bytes(data)
                if digest(path) != wanted.pop(rel):
                    raise ValueError(f"Existing sample differs: {rel}")
        if wanted:
            raise ValueError(f"Missing {len(wanted)} files in the WildReceipt archive")


def cord():
    import pyarrow as pa
    import pyarrow.parquet as parquet

    dest = CACHE / "cord-v2-validation.arrow"
    with TemporaryDirectory(dir=CACHE) as temp:
        if dest.exists():
            with pa.memory_map(str(dest), "r") as stream:
                table = pa.ipc.open_stream(stream).read_all()
        else:
            path = Path(temp) / "validation.parquet"
            download(f"{HF}/datasets/naver-clova-ix/cord-v2/resolve/{CORD_REV}/"
                     "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet", path)
            table = parquet.read_table(path, columns=["ground_truth"])
        texts = table["ground_truth"].to_pylist()
        if hashlib.sha256("\n".join(texts).encode()).hexdigest() != CORD_TEXT_SHA:
            raise ValueError("CORD validation annotation mismatch")
        if not dest.exists():
            part = Path(temp) / "annotations.arrow"
            with pa.ipc.new_stream(str(part), table.schema) as writer:
                writer.write_table(table)
            part.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["sources", "quick", "full"], default="sources", nargs="?")
    mode = parser.parse_args().mode
    snapshot()
    if mode != "sources":
        CACHE.mkdir(exist_ok=True)
        if not os.getenv("WILD_ROOT"):
            wildreceipt()
        if not os.getenv("CORD_VALIDATION"):
            cord()
        if not os.getenv("MINILM_DIR"):
            from huggingface_hub import snapshot_download

            snapshot_download("sentence-transformers/all-MiniLM-L6-v2", revision=MINILM_REV,
                              local_dir=CACHE / "minilm",
                              allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
        if mode == "full":
            models()
    print(f"Ready: {mode}")


if __name__ == "__main__":
    main()
