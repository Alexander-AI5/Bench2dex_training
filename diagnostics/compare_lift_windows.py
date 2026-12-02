"""Compare two policies on the same expert observations and diffusion seeds."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


KEYS = ("demo_id", "object", "side", "part", "lift_frame", "offset", "frame",
        "other_id", "other_frame", "seed")


def read_windows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    windows = {tuple(row[name] for name in KEYS): row for row in rows}
    if not windows or len(windows) != len(rows):
        raise ValueError(f"Empty or duplicate expert windows in {path}")
    return windows


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys():
        raise ValueError("Expert window identity mismatch between runs")
    grouped = defaultdict(list)
    for key, ref in baseline.items():
        cur = candidate[key]
        if not math.isclose(float(ref["hold_mae_rad"]), float(cur["hold_mae_rad"]),
                            rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Expert target mismatch for {key}")
        for obj in (ref["object"], "any"):
            grouped[(int(ref["offset"]), obj, ref["part"])].append((ref, cur))
    for (offset, obj, part), pairs in sorted(grouped.items()):
        ref_mae = [float(r["model_mae_rad"]) for r, _ in pairs]
        cur_mae = [float(c["model_mae_rad"]) for _, c in pairs]
        hold = [float(r["hold_mae_rad"]) for r, _ in pairs]
        yield {
            "offset_frames": offset,
            "object": obj,
            "part": part,
            "windows": len(pairs),
            "baseline_mae_rad": fmean(ref_mae),
            "candidate_mae_rad": fmean(cur_mae),
            "delta_mae_rad": fmean(c - r for c, r in zip(cur_mae, ref_mae)),
            "candidate_lower_mae_windows": sum(c < r for c, r in zip(cur_mae, ref_mae)),
            "hold_mae_rad": fmean(hold),
            "baseline_beats_hold": sum(r < h for r, h in zip(ref_mae, hold)),
            "candidate_beats_hold": sum(c < h for c, h in zip(cur_mae, hold)),
            "baseline_swapped_mae_rad": fmean(float(r["swapped_mae_rad"]) for r, _ in pairs),
            "candidate_swapped_mae_rad": fmean(float(c["swapped_mae_rad"]) for _, c in pairs),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(compare(read_windows(args.baseline), read_windows(args.candidate)))
    temp = args.output.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(args.output)
    for row in rows:
        if row["object"] == "any":
            print(row)


if __name__ == "__main__":
    main()
