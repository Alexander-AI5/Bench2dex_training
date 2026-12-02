"""Run recorded joint targets through the same controller and physics as the policy."""
import csv
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BENCH = ROOT.parent / "Bench2Dex"
N = int(os.environ.get("CONTROL_ATTEMPT", "1"))
RUN = OUT / os.environ.get("CONTROL_OUTPUT",f"run-{N:02d}")
RUN.mkdir(exist_ok=True)
if (RUN / "per_episode.jsonl").exists():
    raise FileExistsError(f"Use a new CONTROL_OUTPUT directory to preserve the existing result: {RUN}")
record = json.loads((ROOT / f"ckpt/evaluation/attempt-{N:02d}.json").read_text())
assert record["result"]["max_episode_steps"] == 2613
anchor = ROOT / record["anchor"]
os.chdir(BENCH)
sys.path.insert(0, str(BENCH))
sys.argv = ["run_policy.py", "--headless", "--device", "cuda:0",
            "--kit_args=--/renderer/multiGpu/enabled=false",
            "--task", record["result"]["scene"], "--robot-key", record["result"]["robot_key"],
            "--policy-type", "REMOTE", "--policy-name", "GR00T_n17",
            "--policy-display-name", "Recorded expert commands diagnostic",
            "--enable-rgb", "--active-dof", "--early-stop", "--generalization-profile", "none",
            "--anchor-hdf5", str(anchor), "--seed", "100000000", "--start-episode", str(N),
            "--num-episodes", "1", "--episode-steps", "871", "--output-dir", str(RUN)]
import run_policy as rp


def write(name, obj):
    (RUN / name).write_text(json.dumps(obj, indent=2) + "\n")


class Expert:
    uses_raw_observation = True
    returns_action_chunks = True

    def __init__(self):
        with h5py.File(anchor) as f:
            self.names = list(f["action/action_names"].asstr()[:])
            self.qnames = list(f["robot/joint_names"].asstr()[:])
            self.commands = f["action/commanded"][:]
            self.state = f["robot/qpos"][:]
            self.valid = f["action/action_valid"][:]
            self.objects = {key: f[f"objects/{key}/pose_world"][:] for key in f["objects"] if key.startswith("obj_")}
        self.first = None
        self.stream = None
        self.writer = None
        self.index = 0

    def reset_model(self, seed=None):
        self.index = 0

    def get_action(self, obs):
        i = self.index
        names = obs["joint_names"]
        qpos = np.asarray(obs["joint_action"]["vector"])
        objects = rp.read_object_states(self.scene_objects, list(self.objects))
        if i == 0:
            self.action_ix = [self.names.index(x) for x in names]
            self.state_ix = [self.qnames.index(x) for x in names]
            self.first = {k: v["pose_world"].copy() for k, v in objects.items()}
            init = {}
            for key, start in self.first.items():
                original = self.objects[key][0]
                a, b = [q[3:].astype(np.float64)/np.linalg.norm(q[3:].astype(np.float64)) for q in (start, original)]
                init[key] = dict(initial_root_delta_m=float(np.linalg.norm(start[:3] - original[:3])),
                                 orientation_delta_deg=float(2*np.degrees(np.arccos(np.clip(abs(a@b), 0, 1)))),
                                 actual=start.tolist(), recorded=original.tolist())
            init["joint_position_rms_rad"] = float(np.sqrt(np.mean((qpos-self.state[0,self.state_ix])**2)))
            init["joint_position_max_rad"] = float(np.max(np.abs(qpos-self.state[0,self.state_ix])))
            init["joint_names"] = names
            write("initial-state.json", init)
        row = {"t_sec": i/20, "recorded_frame": min(i,len(self.commands)-1),
               "qpos_rms_rad": float(np.sqrt(np.mean((qpos-self.state[min(i,len(self.commands)-1),self.state_ix])**2)))}
        for obj, val in objects.items():
            for label, val_ in zip("xyz", val["pose_world"][:3]):
                row[f"{obj}_{label}"] = float(val_)
        if self.stream is None:
            self.stream = (RUN / "object-trace.csv").open("w", newline="", buffering=1)
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        # Preserve the full recording timeline; hold the last valid target over missing actions.
        if i == 0:
            self.command = qpos.copy()
        if i < len(self.valid) and self.valid[i]:
            self.command = self.commands[i,self.action_ix]
        self.index += 1
        return self.command[None].copy()


expert = Expert()
step = rp._step_sim_with_mounted_camera_sync

def capture_scene(sim, camera_rig, interactive_objects, physics_dt, **kwargs):
    expert.scene_objects = interactive_objects
    return step(sim, camera_rig, interactive_objects, physics_dt, **kwargs)


rp._step_sim_with_mounted_camera_sync = capture_scene
rp._load_policy = lambda _: expert
rp.main()
