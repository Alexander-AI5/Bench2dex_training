"""Inspect the simulator's first live Task 26 RGB observation before any policy action."""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT.parent / "Bench2Dex"
os.chdir(BENCH)
sys.path.insert(0, str(BENCH))
out = ROOT / "logs/simulator-preflight"
out.mkdir(exist_ok=True, parents=True)
task = json.loads((ROOT / "manifests/task_config.json").read_text())
anchor = next(f for f in json.loads((ROOT / "manifests/source.json").read_text())["files"] if f["split"] == "eval")
sys.argv = ["run_policy.py", "--headless", "--device", "cuda:0", "--kit_args=--/renderer/multiGpu/enabled=false",
            "--task", "scenes/26_canned_food_tray_line_arrangement.yaml", "--robot-key", task["profile"]["robot_key"],
            "--policy-type", "REMOTE", "--policy-name", "GR00T_n17", "--enable-rgb", "--active-dof",
            "--generalization-profile", "none", "--anchor-hdf5", str(ROOT / anchor["path"]),
            "--num-episodes", "1", "--episode-steps", "1", "--output-dir", str(out)]
import run_policy
from robots.joint_order_utils import reindex_runtime_to_canonical, reindex_canonical_to_runtime


class Probe:
    uses_raw_observation = True
    returns_action_chunks = True

    def reset_model(self, seed=None):
        pass

    def get_action(self, obs):
        p = task["profile"]
        canonical = p["joint_names"]
        runtime = obs["joint_names"]
        assert len(runtime) == len(canonical) == 54 and set(runtime) == set(canonical)
        assert set(obs) == {"robot_key", "language", "joint_action", "observation", "joint_names"}
        assert obs["robot_key"] == p["robot_key"] and obs["language"] == p["prompt"]
        qpos = obs["joint_action"]["vector"]
        assert qpos.shape == (54,) and np.isfinite(qpos).all()
        index = reindex_runtime_to_canonical(np.arange(54), canonical, runtime, context="preflight")
        assert np.array_equal(index, [runtime.index(joint) for joint in canonical])
        assert np.array_equal(reindex_canonical_to_runtime(index, canonical, runtime, context="preflight"), np.arange(54))
        assert set(obs["observation"]) == set(p["camera_map"].values())
        cameras = {}
        for key, camera in p["camera_map"].items():
            rgb = obs["observation"][camera]["rgb"]
            assert rgb.shape == (480,640,3) and rgb.dtype == np.uint8 and rgb.std() > 1
            cameras[key] = {"simulator_camera":camera, "shape":list(rgb.shape), "rgb_std":float(rgb.std())}
        report = {"robot_key":p["robot_key"], "canonical_joints":canonical, "runtime_joints":runtime,
                  "runtime_indices_in_training_order":index.tolist(), "camera_map":cameras,
                  "dataset_anchor":anchor["path"], "policy_queries":0, "applied_policy_actions":0}
        (ROOT / "provenance/simulator_observation.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Observation contract verified at the first policy input.", flush=True)
        os._exit(0)


run_policy._load_policy = lambda args: Probe()
run_policy.main()
raise RuntimeError("Preflight ended without collecting a live observation")
