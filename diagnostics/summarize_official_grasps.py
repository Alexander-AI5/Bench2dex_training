"""Summarize each object's peak kinematic score and benchmark placement credit."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
OBJECTS = {
    "chef": ("obj_002_master_chef_can_2", "place_can_1"),
    "msg": ("obj_171_msg_3", "place_can_2"),
    "milk": ("obj_151_milk_box_4", "place_can_3"),
    "meat": ("obj_010_potted_meat_can_5", "place_can_4"),
}


def main():
    results = sorted((OUT.parent / "ckpt/evaluation").glob("attempt-*.json"))
    if len(results) != 20:
        raise ValueError("Expected all twenty official trials")
    with (OUT / "official_object_stages.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["attempt", "demo", "object", "peak_kinematic_gsi", "placement_credited"])
        for file in results:
            evidence = json.loads(file.read_text())
            row = evidence["result"]
            for name, (obj, stage) in OBJECTS.items():
                peak = row["per_object_best_kinematic_grasp_stability"][obj]
                writer.writerow([row["episode_index"], evidence["demo_id"], name, peak,
                                 int(row["stage_completion"][stage])])


if __name__ == "__main__":
    main()
