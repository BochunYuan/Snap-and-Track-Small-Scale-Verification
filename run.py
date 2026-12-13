"""Run the local verification suite without touching either team repository."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import multiprocessing
import platform
import time

from common import (ROOT, WILD, V12, N_BOOT, check_assets, load_data, rank_key, sha256,
                    write_csv, write_json)


def run_ocr(out):
    # Paddle and PyTorch are isolated so they do not share native thread runtimes.
    import ocr_check
    wild, classes, _, ids = load_data()
    return ocr_check.run(out, wild, classes, ids)


def record_inputs(out, ids):
    from layout_check import N_TRAIN, N_VALID
    from ocr_check import N_OCR
    rows = []
    for split, count in [("train", N_TRAIN), ("validation", N_VALID)]:
        for i, path in enumerate(ids[split][:count]):
            rows.append(dict(split=split, receipt=rank_key(path)[:12], file_name=path,
                             used_in_ocr=int(split == "validation" and i < N_OCR),
                             sha256=sha256(WILD / path)))
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image in field experiment")
    write_csv(out / "wildreceipt_sample.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Skip PaddleOCR and both transformer fine-tunes")
    parser.add_argument("--record", action="store_true", help="Create the initial results/ folder once")
    args = parser.parse_args()
    if args.record and args.quick:
        parser.error("--record requires the full run")
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    commit = check_assets(full=not args.quick)
    wild, classes, data, ids = load_data()
    out = (ROOT / "results" if args.record else
           ROOT / "runs" / started.strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True, exist_ok=False)
    print(f"Writing a new run to {out}", flush=True)
    record_inputs(out, ids)
    packages = ["numpy", "scipy", "scikit-learn", "pyarrow", "Pillow", "torch",
                "transformers", "sentence-transformers", "matplotlib", "datasets"]
    if not args.quick:
        packages += ["paddlepaddle", "paddlex", "paddleocr"]
    meta = dict(started_utc=started.isoformat(), mode="quick" if args.quick else "full",
                git_commit=commit, python=platform.python_version(), system=platform.system(),
                arch=platform.machine(), packages={p: version(p) for p in packages},
                script_hashes={p.name: sha256(p) for p in sorted(ROOT.glob("*.py"))},
                lock_hashes={p.name: sha256(p) for p in sorted(ROOT.glob("*.lock.json"))},
                wild_train_txt=sha256(WILD / "train.txt"), wild_classes=sha256(WILD / "class_list.txt"),
                v12_sha256={s: sha256(V12 / f"{s}.jsonl") for s in data},
                eligible_rows={s: len(rows) for s, rows in data.items()}, bootstrap_draws=N_BOOT)
    write_json(out / "run.json", meta)
    import layout_check
    import pairing_check
    import category_check

    results = {}
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
        if not args.quick:
            ocr_task = worker.submit(run_ocr, out)
        results["layout"] = layout_check.run(out, wild, classes, ids)
        results["pairing"] = pairing_check.run(out)
        results["category"] = category_check.run(out, data)
        if not args.quick:
            import layoutlm_check
            import distilbert_check
            results["layoutlmv3"] = layoutlm_check.run(out, wild, classes, ids)
            results["ocr"] = ocr_task.result()
            results["distilbert"] = distilbert_check.run(out, data)
    write_json(out / "summary.json", results)
    meta["elapsed_seconds"] = round(time.monotonic() - clock, 2)
    meta["artifacts"] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != "run.json"}
    write_json(out / "run.json", meta)
    print(f"Completed in {meta['elapsed_seconds']}s. Summary: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
