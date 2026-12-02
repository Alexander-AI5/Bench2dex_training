"""Read the simulator's assigned fingertips and target poses at 20 Hz after physics."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


TARGET_HANDS = {
    "obj_002_master_chef_can_2": "left",
    "obj_171_msg_3": "left",
    "obj_151_milk_box_4": "multi_right",
    "obj_010_potted_meat_can_5": "multi_right",
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HANDS = ("left", "multi_right")
STRIDE = 3


def longest_seconds(mask, sample_dt):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return float(max((end - start for start, end in edges), default=0) * sample_dt)


def phase_scores(tips, poses, bounds, sample_dt):
    scores = {}
    for i, (name, side) in enumerate(TARGET_HANDS.items()):
        pose = poses[:, i]
        rot = Rotation.from_quat(pose[:, 3:])
        lo, hi = np.asarray(bounds[name])
        center = pose[:, :3] + rot.apply((lo + hi) / 2)
        lift = center[:, 2] - center[0, 2]
        hand = tips[:, HANDS.index(side)]
        loc = np.stack([rot.inv().apply(hand[:, j] - pose[:, :3]) for j in range(len(FINGERS))], axis=1)
        gaps = np.linalg.norm(np.maximum(0, np.maximum(lo - loc, loc - hi)), axis=2)
        dual = np.maximum(gaps[:, 0], gaps[:, 1:].min(axis=1))
        scores[name] = {
            "hand": side,
            "min_thumb_and_other_gap_mm": float(1000 * dual.min()),
            "longest_thumb_and_other_le20mm_s": longest_seconds(dual <= .02, sample_dt),
            "longest_near_and_raised_s": longest_seconds((dual <= .02) & (lift > .02), sample_dt),
            "max_center_lift_mm": float(1000 * lift.max()),
            "longest_center_lift_gt20mm_s": longest_seconds(lift > .02, sample_dt),
        }
    return scores


def install(run_policy):
    from benchmark.metric_tracker import MetricTracker

    anchor = Path(run_policy.args_cli.anchor_hdf5)
    with h5py.File(anchor) as source:
        bounds = json.loads(source["meta/local_bboxes"][()])
    robot = indices = None
    samples = []
    command_context = run_policy._joint_command_context
    update = MetricTracker.update

    def command(art, *args, **kwargs):
        nonlocal robot, indices
        if robot is None:
            robot = art
            names = list(art.body_names)
            indices = [names.index(f"{side}_{finger}_fingertip") for side in HANDS for finger in FINGERS]
        return command_context(art, *args, **kwargs)

    def observe(tracker, states, *, sim_step, **kwargs):
        result = update(tracker, states, sim_step=sim_step, **kwargs)
        if robot is not None and sim_step % STRIDE == 0:
            tips = robot.data.body_link_pos_w[0].detach().cpu().numpy()[indices].reshape(2, 5, 3)
            poses = np.stack([states[name]["pose_world"] for name in TARGET_HANDS])
            samples.append((sim_step, tips, poses, kwargs["dt"]))
        return result

    def save():
        steps, tips, poses, dts = map(np.asarray, zip(*samples))
        if len(steps) > 1 and (np.diff(steps) != STRIDE).any():
            raise ValueError("Incomplete geometric observations")
        sample_dt = float(dts[0] * STRIDE)
        out = Path(run_policy.args_cli.output_dir)
        np.savez_compressed(out / "grasp-trace.npz", physics_steps=steps, fingertips_w=tips, poses_w_xyzw=poses)
        summary = {
            "attempt": run_policy.args_cli.start_episode,
            "demo_id": int(anchor.stem.split("_")[1]),
            "source_bounds": "official anchor meta/local_bboxes",
            "first_step": int(steps[0]), "last_step": int(steps[-1]), "samples": len(steps),
            "sample_dt_s": sample_dt, "objects": phase_scores(tips, poses, bounds, sample_dt),
        }
        (out / "grasp.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    finalize = MetricTracker.finalize

    def finish(tracker, *args, **kwargs):
        result = finalize(tracker, *args, **kwargs)
        try:
            save()
        except Exception as error:
            print(f"Optional geometric observations unavailable: {error}", flush=True)
        return result

    run_policy._joint_command_context = command
    MetricTracker.update = observe
    MetricTracker.finalize = finish
