"""Fetch NVIDIA's generic N1.7 checkpoint, verifying the published weight digests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

MIRROR = "https://modelscope.cn/models/nv-community/GR00T-N1.7-3B"
REVISION = "b7cdc0c506aae8cdac4f0601e497c858e5dff353"
HF_REVISION = "373d34e2723d928870157d07dc216a19a624b5bb"
WEIGHTS = {
    "model-00001-of-00002.safetensors": "8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d",
    "model-00002-of-00002.safetensors": "c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661",
}
FILES = {*WEIGHTS, "config.json", "model.safetensors.index.json", "processor_config.json",
         "embodiment_id.json", "statistics.json", "LICENSE", "README.md"}


def fetch(entry):
    name = entry["Path"]
    expected = WEIGHTS.get(name, entry["Sha256"])
    assert expected == entry["Sha256"], name
    path = destination / name
    partial = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(["curl", "-fLsS", "--retry", "8", "--retry-all-errors",
                        "-C", "-", "-o", str(partial), f"{MIRROR}/resolve/{REVISION}/{name}"], check=True)
    candidate = path if path.exists() else partial
    digest = hashlib.sha256()
    with candidate.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {candidate}")
    if candidate == partial:
        partial.replace(path)
    print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    destination.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://modelscope.cn/api/v1/models/nv-community/GR00T-N1.7-3B/repo/files?Revision={REVISION}&Recursive=true", timeout=60) as response:
        entries = [f for f in json.load(response)["Data"]["Files"] if f["Path"] in FILES]
    if len(entries) != len(FILES):
        raise RuntimeError("Base file list is incomplete")
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(fetch, entries))
