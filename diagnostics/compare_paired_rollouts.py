"""Validate matched simulator rollouts and count per-object outcomes in the two runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import atomic_write, check_result, sha256
from summarize_official_grasps import OBJECTS


def read(path):
    return json.loads(path.read_text())


def validated_attempt(folder, i, digest):
    evidence = read(folder / f"attempt-{i:02}.json")
    if evidence["checkpoint_sha256"] != digest:
        raise ValueError(f"Unexpected checkpoint in {folder}, episode {i}")
    row = evidence["result"]
    check_result(row, i, row["max_episode_steps"])
    replay = evidence["replay"]
    path = folder / replay["file"]
    if sha256(path) != replay["sha256"]:
        raise ValueError(f"Replay hash differs: {path}")
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate,codec_name",
        "-of", "json", str(path),
    ]))["streams"][0]
    if ((stream["width"], stream["height"], stream["codec_name"], stream["avg_frame_rate"])
            != (640, 480, "h264", "5/1") or int(stream["nb_read_frames"]) != replay["camera_frames"]
            or replay["camera_frames"] != (row["steps"] + 11) // 12):
        raise ValueError(f"Incomplete replay: {path}")
    return evidence


def official_counts(records):
    rows = [e["result"] for e in records]
    by_object = {}
    for name, (obj, stage) in OBJECTS.items():
        peaks = [row["per_object_best_kinematic_grasp_stability"][obj] for row in rows]
        by_object[name] = {
            "episodes_with_positive_peak_kinematic_gsi": sum(x > 0 for x in peaks),
            "episodes_with_stage_credit": sum(r["stage_completion"][stage] for r in rows),
        }
    return {"successes": sum(r["stable_success"] for r in rows), "official_by_object": by_object}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_evaluation", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "ckpt/paired-rollouts.json")
    args = parser.parse_args()
    current = ROOT / "ckpt/evaluation"
    folders = (args.baseline_evaluation, current)
    identities = [read(folder / "checkpoint.json")["model.safetensors"] for folder in folders]
    records = [[], []]
    per_object = {key: {"dual_near_0p5s": 0, "lift_0p5s": 0, "simultaneous_near_lift_0p5s": 0}
                  for key in OBJECTS}
    paired = []
    missing_geometry = []
    protocol = ("episode_index", "scene", "robot_key", "episode_seed", "seed_policy",
                "evaluation_protocol", "perturbation_axis", "max_episode_steps", "dwell_time_s")
    for i in range(1, 21):
        old, new = [validated_attempt(folder, i, digest) for folder, digest in zip(folders, identities)]
        if (any(old[k] != new[k] for k in ("anchor_sha256", "demo_id", "anchor"))
                or any(old["result"][k] != new["result"][k] for k in protocol)):
            raise ValueError(f"Trial {i} is not paired")
        if new.get("geometry_status") != "unavailable":
            phases = read(current / f"grasp-{i:02}.json")
            if (phases["demo_id"] != new["demo_id"] or phases["checkpoint_sha256"] != identities[1]
                    or phases["anchor_sha256"] != new["anchor_sha256"]
                    or phases["samples"] != (new["result"]["steps"] + 2) // 3):
                raise ValueError(f"Geometric observations do not match trial {i}")
            for key, (obj, _) in OBJECTS.items():
                p = phases["objects"][obj]
                for count, duration in zip(per_object[key], ("longest_thumb_and_other_le20mm_s",
                        "longest_center_lift_gt20mm_s", "longest_near_and_raised_s")):
                    per_object[key][count] += int(p[duration] >= .5)
        else:
            missing_geometry.append(i)
        paired.append({"attempt": i, "demo_id": new["demo_id"], "seed": new["result"]["episode_seed"],
                       "baseline_success": old["result"]["stable_success"], "new_success": new["result"]["stable_success"]})
        records[0].append(old)
        records[1].append(new)

    report = {
        "paired_episodes": len(paired), "baseline_sha256": identities[0], "new_sha256": identities[1],
        "baseline": official_counts(records[0]), "new": official_counts(records[1]),
        "new_geometry_episodes_by_object": per_object,
        "new_geometry_available_episodes": len(paired) - len(missing_geometry),
        "new_geometry_missing_attempts": missing_geometry,
        "geometry": {"sample_hz": 20, "required_consecutive_samples": 10, "near": "Assigned thumb and any other fingertip each <=20 mm from official local object box",
                     "lift": "Object box center >20 mm above its initial sampled height",
                     "simultaneous": "near and lift are true over the same consecutive samples"},
        "episodes": paired,
    }
    atomic_write(args.output, json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
