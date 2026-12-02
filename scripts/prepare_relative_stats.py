"""Compute per-offset joint displacement statistics from complete frozen train windows."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"


def build():
    train = MANIFESTS / "train.json"
    source = json.loads((MANIFESTS / "source.json").read_text())
    rows = json.loads(train.read_text())
    keys = {(r["demo_id"], r["path"]) for r in rows}
    expected = {(r["demo_id"], r["path"]) for r in source["files"] if r["split"] == "train"}
    if len(rows) != len(keys) or keys != expected or {k[0] for k in keys}.intersection(source["heldout_original_ids"]):
        raise ValueError("Unexpected train split for relative action statistics")
    horizon = json.loads((MANIFESTS / "task_config.json").read_text())["profile"]["action_horizon"]
    blocks = []
    for row in rows:
        frames = np.concatenate([np.arange(a, b) for a, b in row["valid_ranges"]])
        if not np.all(np.diff(frames) == 1) or len(frames) - horizon + 1 != row["windows"]:
            raise ValueError(f"Expected complete continuous windows in {row['path']}")
        with h5py.File(ROOT / row["path"], "r") as episode:
            states = episode["robot/qpos"][:][frames][:, row["state_columns"]]
            actions = episode["action/commanded"][:][frames][:, row["action_columns"]]
        windows = np.lib.stride_tricks.sliding_window_view(actions, horizon, axis=0).swapaxes(1, 2)
        blocks.append(windows - states[:len(windows), None])
    residuals = np.concatenate(blocks)
    quantiles = np.quantile(residuals, [0.01, 0.99], axis=0)
    values = dict(min=residuals.min(0), max=residuals.max(0),
                  mean=np.mean(residuals, axis=0, dtype=np.float64),
                  std=np.std(residuals, axis=0, dtype=np.float64), q01=quantiles[0], q99=quantiles[1])
    stats = json.loads((MANIFESTS / "statistics.json").read_text())
    stats["new_embodiment"]["relative_action"] = {"qpos": {k: v.tolist() for k, v in values.items()}}
    return stats, hashlib.sha256(train.read_bytes()).hexdigest(), residuals.shape


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MANIFESTS / "statistics-relative.json")
    args = parser.parse_args()
    stats, train_hash, shape = build()
    temp = args.output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(stats, indent=2) + "\n")
    temp.replace(args.output)
    print(f"train {train_hash} residual tensor {shape} stats {hashlib.sha256(args.output.read_bytes()).hexdigest()}")
