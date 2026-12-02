"""Stratified sampling of full action windows around the first sustained object lift."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OBJECTS = {
    "chef": "obj_002_master_chef_can_2",
    "msg": "obj_171_msg_3",
    "milk": "obj_151_milk_box_4",
    "meat": "obj_010_potted_meat_can_5",
}
OFFSETS = (-12, 8)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest():
    manifest_dir = ROOT / "manifests"
    train_file = manifest_dir / "train.json"
    source = json.loads((manifest_dir / "source.json").read_text())
    rows = json.loads(train_file.read_text())
    train = {(r["demo_id"], r["path"]) for r in rows}
    official = {(r["demo_id"], r["path"]) for r in source["files"] if r["split"] == "train"}
    demo_ids = {r["demo_id"] for r in rows}
    if train != official or len(train) != len(rows) or demo_ids.intersection(source["heldout_original_ids"]):
        raise ValueError("Training split differs from the official frozen split")
    horizon = json.loads((manifest_dir / "task_config.json").read_text())["profile"]["action_horizon"]
    events = []
    offset = 0
    for row in rows:
        # Windows.sample uses the ordinal of the first frame in the frozen valid-frame list.
        all_frames = np.concatenate([np.arange(a, b) for a, b in row["valid_ranges"]])
        if len(all_frames) - horizon + 1 != row["windows"] or not np.all(np.diff(all_frames) == 1):
            raise ValueError(f"Unexpected window alignment in {row['path']}")
        first, last = int(all_frames[0]), int(all_frames[-horizon])
        with h5py.File(ROOT / row["path"], "r") as replay:
            for name, key in OBJECTS.items():
                z = replay[f"objects/{key}/pose_world"][:row["homing_cutoff_exclusive"], 2].astype(float)
                above = z >= z[0] + 0.02
                sustained = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
                if not sustained.size:
                    raise ValueError(f"No sustained lift of {key} in {row['path']}")
                lift = int(sustained[0])
                left, right = lift + OFFSETS[0], lift + OFFSETS[1]
                if not first <= left <= right <= last:
                    raise ValueError(f"Lift window crosses the usable range in {row['path']}")
                events.append({"path": row["path"], "demo_id": row["demo_id"], "object": name,
                               "lift_frame": lift, "first_start_frame": left, "last_start_frame": right,
                               "first_global_index": offset + left - first,
                               "last_global_index": offset + right - first})
        offset += row["windows"]
    manifest = {"version": 1, "train_sha256": sha256(train_file), "horizon": horizon,
                "total_windows": offset, "object_hdf5_keys": OBJECTS,
                "lift_threshold_m": 0.02, "sustained_frames": 3, "start_offsets_inclusive": OFFSETS,
                "training_replays": len(rows), "training_demos": len(demo_ids), "events": events}
    sampler = GraspSampler(manifest)
    manifest["bucket_sizes"] = dict(zip(sampler.names, map(len, sampler.pools)))
    return manifest


class GraspSampler:
    names = (*OBJECTS, "complement")

    def __init__(self, manifest):
        total = manifest["total_windows"]
        self.labels = np.full(total, 4, dtype=np.uint8)
        for event in manifest["events"]:
            a, b = event["first_global_index"], event["last_global_index"] + 1
            if not (0 <= a < b <= total and b-a == 21) or (self.labels[a:b] != 4).any():
                raise ValueError(f"Overlapping or invalid grasp window: {event}")
            self.labels[a:b] = self.names.index(event["object"])
        self.pools = [np.flatnonzero(self.labels == i) for i in range(len(self.names))]
        expected = (1260, 1260, 1260, 1260, 32338)
        if len(manifest["events"]) != 240 or tuple(map(len, self.pools)) != expected:
            raise ValueError("Unexpected event/window totals for the frozen Task 26 split")

    def schedule(self, steps, seed, batch_size, step_offset=0):
        if batch_size != 8:
            raise ValueError("The grasp50 protocol requires global batch size 8")
        schedule = np.empty((steps, batch_size), dtype="<i8")
        for step in range(steps):
            rng = np.random.default_rng([seed, step_offset + step + 1])
            picks = [pool[rng.integers(len(pool))] for pool in self.pools[:4]]
            picks.extend(rng.choice(self.pools[4], size=4, replace=False))
            schedule[step] = rng.permutation(picks)
        return schedule

    def audit(self, schedule, completed):
        used = schedule[:completed]
        counts = np.bincount(self.labels[used].ravel(), minlength=len(self.names))
        return {"completed_steps": completed, "draws": int(used.size),
                "draws_by_bucket": dict(zip(self.names, map(int, counts))),
                "global_index_sha256_le_int64": hashlib.sha256(used.tobytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "manifests/grasp50.json")
    args = parser.parse_args()
    manifest = build_manifest()
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(manifest['events'])} lift events; window counts {manifest['bucket_sizes']}")
    print(f"{args.output.name} sha256 {sha256(args.output)}")
