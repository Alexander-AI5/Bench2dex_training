"""Apply this server's Bench2Dex terminal predicate to HDF5 states at 20 Hz."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT.parent / "Bench2Dex"))
from success.custom import task_26_canned_food_tray_line_arrangement as task


def audit():
    rows = []
    for entry in json.loads((ROOT / "manifests/source.json").read_text())["files"]:
        with h5py.File(ROOT / entry["path"]) as f:
            cutoff = np.searchsorted(f["time/sim_step"][:],f["meta/homing_start_sim_step"][()])
            source = {key:{field:f[f"objects/{key}/{field}"][:cutoff] for field in ("pose_world","lin_vel_world","ang_vel_world")}
                      for key in [*task._ALL_OBJ_IDS,"obj_130_tray_1"]}
            valid = f["frame_valid"][:cutoff]
            longest, streak, first = 0, 0, None
            per_stage = {}
            expected_ids = list(task._ALL_OBJ_IDS)
            last_valid = np.flatnonzero(valid)[-1]
            for i in range(cutoff):
                states = {key:{field: value[i] for field,value in fields.items()} for key,fields in source.items()}
                success = bool(valid[i] and task.check_success(states,{},{"phase":"terminal"}))
                if i == last_valid:
                    per_stage = {key: bool(task.check_success(states, {}, {"phase":"stage", "object":key})) for key in expected_ids}
                streak = streak+1 if success else 0
                longest = max(longest, streak)
                if streak >= 11 and first is None:
                    first = i/20
            rows.append({"split":entry["split"],"file":entry["path"],"demo_id":entry["demo_id"],
                         "stable_success_stored":bool(f["metrics/episode/stable_success"][()]),
                         "last_valid_prehoming_stages_independent":per_stage, "longest_terminal_sample_streak":longest, "first_0p5s_at_20Hz_s":first})
    (OUT/"terminal-recomputed.json").write_text(json.dumps(rows,indent=2)+"\n")
    for split in ("train","eval"):
        selected=[r for r in rows if r["split"]==split]
        print(split,len(selected),sum(r["first_0p5s_at_20Hz_s"] is not None for r in selected),
              min(r["longest_terminal_sample_streak"] for r in selected))


if __name__ == "__main__":
    audit()
