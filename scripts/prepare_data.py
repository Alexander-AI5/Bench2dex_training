"""Index validated RGB records and compute train-only absolute joint statistics."""
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"


def save(name, data):
    destination = MANIFESTS / name
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(destination)


def columns(dataset, names):
    recorded = dataset.asstr()[:].tolist()
    if len(recorded) != len(set(recorded)):
        raise ValueError(f"Duplicated names in {dataset.name}")
    return [recorded.index(name) for name in names]


def summarize(arrays):
    values = np.concatenate(arrays).astype(np.float64)
    limits = np.quantile(values, [0.01, 0.99], axis=0)
    metrics = dict(min=values.min(0), max=values.max(0), mean=values.mean(0),
                   std=values.std(0), q01=limits[0], q99=limits[1])
    return {"qpos": {key: value.tolist() for key, value in metrics.items()}}


def index_record(entry, profile):
    path = ROOT / entry["path"]
    names = profile["joint_names"]
    with h5py.File(path) as f:
        expected = {"meta/scene_name": "26_canned_food_tray_line_arrangement",
                    "meta/robot_key": profile["robot_key"], "action/action_type": "absolute",
                    "meta/instruction": profile["prompt"]}
        for key, value in expected.items():
            if f[key].asstr()[()] != value:
                raise ValueError(f"{path}: unexpected {key}")
        if float(f["meta/effective_fps"][()]) != 20.0:
            raise ValueError(f"{path}: unexpected effective FPS")
        scene = json.loads(f["meta/scene_generalization_sample"].asstr()[()])
        if scene.get("robot_key") != profile["robot_key"] or not scene.get("appearance"):
            raise ValueError(f"{path}: incomplete scene metadata")
        if entry["split"] == "eval":
            return None
        steps = f["time/sim_step"][:]
        if np.any(np.diff(steps) < 0):
            raise ValueError(f"{path}: sim steps out of order")
        cutoff = int(np.searchsorted(steps, int(f["meta/homing_start_sim_step"][()])))
        if not 0 < cutoff < len(steps):
            raise ValueError(f"{path}: homing marker outside recording")
        state_columns = columns(f["robot/joint_names"], names)
        action_columns = columns(f["action/action_names"], names)
        state = f["robot/qpos"][:cutoff]
        action = f["action/commanded"][:cutoff]
        valid = (f["frame_valid"][:cutoff] & f["action/action_valid"][:cutoff]
                 & np.isfinite(action).all(1) & np.isfinite(state).all(1))
        frames = int(valid.sum())
        windows = frames - profile["action_horizon"] + 1
        if windows < 1:
            raise ValueError(f"{path}: too short for action horizon")
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        ranges = edges.reshape(-1, 2).tolist()
        first_valid = int(edges[0])
        for camera in profile["camera_map"].values():
            rgb = f[f"cameras/{camera}/rgb"]
            if len(rgb) != len(steps):
                raise ValueError(f"{path}: camera and state lengths differ")
            with Image.open(BytesIO(bytes(rgb[first_valid]))) as image:
                if image.size != (640, 480) or image.mode != "RGB":
                    raise ValueError(f"{path}: unexpected RGB format")
                image.load()
    row = {"demo_id": entry["demo_id"], "path": entry["path"], "frames": frames,
           "homing_cutoff_exclusive": cutoff, "valid_ranges": ranges, "windows": windows,
           "state_columns": state_columns, "action_columns": action_columns}
    return row, state[valid][:, state_columns], action[valid][:, action_columns]


def main():
    source = json.loads((MANIFESTS / "source.json").read_text())
    profile = json.loads((MANIFESTS / "task_config.json").read_text())["profile"]
    entries = source["files"]
    groups = {split: {row["demo_id"] for row in entries if row["split"] == split}
              for split in ("train", "eval")}
    if groups["train"] & groups["eval"] or (len(groups["train"]), len(groups["eval"])) != (30, 20):
        raise ValueError("Unexpected split or overlap between training and evaluation")
    rows, states, actions = [], [], []
    for entry in entries:
        result = index_record(entry, profile)
        if result is not None:
            row, state, action = result
            rows.append(row)
            states.append(state)
            actions.append(action)
    stats = {"new_embodiment": {"state": summarize(states), "action": summarize(actions)}}
    save("statistics.json", stats)
    save("train.json", rows)
    print(json.dumps({"train_replays": len(rows), "train_originals": len(groups["train"]),
                      "heldout_originals": len(groups["eval"]), "frames": sum(r["frames"] for r in rows),
                      "windows": sum(r["windows"] for r in rows)}))


if __name__ == "__main__":
    main()
