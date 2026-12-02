"""Sample approach, initial lift and stable placement from training demonstrations."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from grasp_sampling import ROOT, OBJECTS, GraspSampler, sha256

class PhaseSampler(GraspSampler):
    names = ("approach", "lift", "placement", "other")

    def __init__(self, manifest):
        self.labels = np.full(manifest["total_windows"], 3, dtype=np.uint8)
        for name, start, stop in manifest["ranges"]:
            self.labels[start:stop] = self.names.index(name)
        self.pools = [np.flatnonzero(self.labels == i) for i in range(4)]
        if [len(x) for x in self.pools] != manifest["bucket_sizes"]:
            raise ValueError("Phase manifest or bucket counts changed")

    def schedule(self, steps, seed, batch_size, step_offset=0):
        if batch_size != 14:
            raise ValueError("Expected a seven-rank global batch of 14")
        schedule = np.empty((steps, batch_size), dtype="<i8")
        weights = json.loads((ROOT / "ckpt/decision.json").read_text())["phase_counts"]
        assert len(weights)==len(self.pools) and sum(weights)==batch_size
        for step in range(steps):
            rng = np.random.default_rng([seed, step_offset + step + 1])
            picks = [rng.choice(pool, count, replace=False) for pool,count in zip(self.pools, weights)]
            schedule[step] = rng.permutation(np.concatenate(picks))
        return schedule

def build():
    sys.path.insert(0, str(ROOT.parent / "Bench2Dex"))
    from success.custom import task_26_canned_food_tray_line_arrangement as task
    manifest_dir = ROOT / "manifests"
    grasp = json.loads((manifest_dir / "grasp50.json").read_text())
    path = manifest_dir / "train.json"
    assert sha256(path) == grasp["train_sha256"]
    lifts = {(x["path"], x["object"]):x["lift_frame"] for x in grasp["events"]}
    ranges, events = [], []
    offset = 0
    for row in json.loads(path.read_text()):
        with h5py.File(ROOT / row["path"]) as f:
            cutoff = row["homing_cutoff_exclusive"]
            valid = f["frame_valid"][:cutoff]
            source = {k:{v:f[f"objects/{k}/{v}"][:cutoff] for v in ("pose_world","lin_vel_world","ang_vel_world")}
                      for k in [*OBJECTS.values(),"obj_130_tray_1"]}
            first = row["valid_ranges"][0][0]
            for name, key in OBJECTS.items():
                lift = lifts[row["path"],name]
                streak = 0
                for i in range(lift,cutoff):
                    state = {k:{v:a[i] for v,a in source[k].items()} for k in (key,"obj_130_tray_1")}
                    ok = valid[i] and task.check_success(state,{},{"phase":"stage","object":key})
                    streak = streak + 1 if ok else 0
                    if streak >= 11:
                        break
                if streak < 11:
                    raise ValueError((row["path"],name,"missing stable placement"))
                placed = i - 10
                events.append(dict(path=row["path"],demo_id=row["demo_id"],object=name,lift=lift,placed=placed))
                for phase,a,b in (("approach",lift-40,lift-13),("lift",lift-12,lift+8),("placement",placed-16,placed+10)):
                    start,stop=max(first,a),min(first+row["windows"],b+1)
                    if start < stop:
                        ranges.append((phase, offset+start-first,offset+stop-first))
        offset += row["windows"]
    labels = np.full(offset,3)
    for phase,a,b in ranges:
        labels[a:b] = PhaseSampler.names.index(phase)
    result = dict(train_sha256=sha256(path),total_windows=offset,ranges=ranges,events=events,
                  bucket_sizes=np.bincount(labels,minlength=4).tolist())
    PhaseSampler(result)
    (manifest_dir/"expert-phases.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Training events",len(events),"bucket sizes",result["bucket_sizes"],flush=True)

if __name__ == "__main__":
    build()
