"""Download the exact official Task 26 recordings used by this experiment."""
import argparse
import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "391aa2e06267733dab9585fc496be3fe7a2548ce"
API = "https://www.modelscope.cn/api/v1/datasets/Bench2Dex/teleopdata/repo"
FOLDER = "dataset/26_canned_food_tray_line_arrangement/replay-generalization"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/replay-generalization"
HELDOUT = set(random.Random(26).sample(range(50), 20))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_file(entry):
    destination = ROOT / entry["path"]
    temporary = destination.with_suffix(".partial")
    if destination.is_file() and sha256(destination) == entry["sha256"]:
        return
    params = {"Revision": REVISION, "FilePath": entry["source_path"]}
    for attempt in range(5):
        try:
            with requests.get(API, params=params, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                digest = hashlib.sha256()
                with temporary.open("wb") as stream:
                    for block in response.iter_content(1 << 20):
                        stream.write(block)
                        digest.update(block)
            if temporary.stat().st_size != entry["size"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"download validation failed for {destination}")
            temporary.replace(destination)
            print(entry["path"], flush=True)
            return
        except (requests.RequestException, OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "manifests/source.json"
    manifest.parent.mkdir(exist_ok=True)
    if manifest.is_file():
        entries = json.loads(manifest.read_text())["files"]
    else:
        response = requests.get(API + "/tree", params={
            "Revision": REVISION, "Root": FOLDER, "PageSize": 400, "PageNumber": 1,
        }, timeout=30)
        response.raise_for_status()
        entries = []
        covered = set()
        for item in response.json()["Data"]["Files"]:
            match = re.fullmatch(r"episode_(\d{6})(_1)?\.hdf5", item["Name"])
            if not match:
                continue
            demo_id = int(match[1])
            covered.add((demo_id, bool(match[2])))
            if demo_id in HELDOUT and match[2]:
                continue
            entries.append({
                "demo_id": demo_id, "split": "eval" if demo_id in HELDOUT else "train",
                "path": str((RAW / item["Name"]).relative_to(ROOT)),
                "source_path": item["Path"], "size": item["Size"], "sha256": item["Sha256"],
            })
        if covered != {(i, variant) for i in range(50) for variant in (True, False)}:
            raise ValueError("Unexpected upstream file inventory")
        document = {"dataset": "Bench2Dex/teleopdata", "modelscope_revision": REVISION,
                    "split_seed": 26, "heldout_original_ids": sorted(HELDOUT), "files": entries}
        manifest.write_text(json.dumps(document, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(get_file, entries))


if __name__ == "__main__":
    main()
