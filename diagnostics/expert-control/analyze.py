"""Audit object heights and recorded benchmark labels for all source demonstrations."""
import csv
import json
from collections import Counter
from pathlib import Path
import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
frames_per_second = 20
objects = ["obj_002_master_chef_can_2", "obj_171_msg_3", "obj_151_milk_box_4", "obj_010_potted_meat_can_5"]


def height_summary(poses):
    z = poses[:, 2]
    above = np.where(z >= z[0] + 0.02)[0]
    return {"peak_root_lift_cm": float((z.max() - z[0]) * 100), "first_2cm_sec": float(above[0]/frames_per_second) if len(above) else None}


def audit():
    source = json.loads((ROOT / "manifests/source.json").read_text())
    records = []
    for entry in source["files"]:
        with h5py.File(ROOT / entry["path"]) as f:
            def label(name):
                return f[f"metrics/episode/{name}"][()].item()
            cutoff = np.searchsorted(f["time/sim_step"][:], f["meta/homing_start_sim_step"][()])
            obj = {key: height_summary(f[f"objects/{key}/pose_world"][:cutoff]) for key in objects}
            records.append({"split":entry["split"],"demo_id":entry["demo_id"],"file":entry["path"],
                            "terminal":label("stable_success"), "ever_instant":label("ever_instant_success"),
                            "latched_stages":label("latched_stage_completion_rate"), "last_stages":label("current_stage_completion_rate"),
                            "objects":obj})
    summary = {}
    for split in ("train", "eval"):
        rows = [r for r in records if r["split"] == split]
        obj = {}
        for key in objects:
            lift = np.array([r["objects"][key]["peak_root_lift_cm"] for r in rows])
            obj[key] = {"n_at_least_2cm":int((lift >= 2).sum()), "median_lift_cm":float(np.median(lift)), "min_cm":float(lift.min()), "max_cm":float(lift.max())}
        summary[split] = {"n_replays":len(rows), "n_originals":len(set(r["demo_id"] for r in rows)), "n_terminal":sum(r["terminal"] for r in rows),
                          "n_ever_instant":sum(r["ever_instant"] for r in rows),
                          "latched_stages_histogram":dict(Counter(r["latched_stages"] for r in rows)),
                          "last_stages_histogram":dict(Counter(r["last_stages"] for r in rows)),
                          "objects":obj}
    (OUT / "source-audit.json").write_text(json.dumps(dict(summary=summary,records=records),indent=2)+"\n")


def review(run):
    trace = list(csv.DictReader((run / "object-trace.csv").open()))
    r = json.loads((run / "per_episode.jsonl").read_text())
    stages = {k:r[k] for k in ("stage_completion","stage_first_completion_step","stable_success","terminated_reason","steps")}
    stage_lifts = {}
    for key in objects:
        pos = np.array([[float(row[f"{key}_{axis}"]) for axis in "xyz"] for row in trace])
        stage_lifts[key] = height_summary(pos)
    (run / "diagnostic-summary.json").write_text(json.dumps({"stages":stages,"objects":stage_lifts,
        "tracking_median_rms_rad":float(np.median([float(row["qpos_rms_rad"]) for row in trace]))},indent=2) + "\n")


if __name__ == "__main__":
    audit()
    for run in OUT.glob("run-*"):
        if (run / "object-trace.csv").is_file() and (run / "per_episode.jsonl").is_file() and (run / "per_episode.jsonl").stat().st_size:
            review(run)
