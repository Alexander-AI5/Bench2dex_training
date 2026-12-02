"""Run fixed tail scenes on an independent GPU pair. Primary owns all final scores."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time

from evaluate import EVAL, ROOT, anchors, atomic_write, check_result, policy_server, rollout_budget, run_episode, sha256

MEDIA = EVAL / "worker2"
PLAN = MEDIA / "allocation.json"


def load(path):
    return json.loads(path.read_text())


def adopt_if_reserved(argv):
    if not PLAN.is_file():
        return False
    attempt = int(argv[argv.index("--start-episode") + 1])
    allocation = load(PLAN)
    if not allocation["first"] <= attempt <= allocation["last"]:
        return False
    raw = Path(argv[argv.index("--output-dir") + 1])
    expected_checkpoint = raw.parents[1].name
    if allocation["checkpoint_sha256"] != expected_checkpoint:
        return False
    evidence = MEDIA / f"attempt-{attempt:02}.json"
    while not evidence.exists():
        if (MEDIA / "driver-failed").is_file():
            raise RuntimeError(f"Parallel worker exhausted its retries on reserved episode {attempt}")
        if not PLAN.exists():
            return False
        time.sleep(1)
    saved = load(evidence)
    expected_anchor = Path(argv[argv.index("--anchor-hdf5") + 1])
    if (ROOT / saved["anchor"] != expected_anchor or saved["checkpoint_sha256"] != expected_checkpoint
            or sha256(expected_anchor) != saved["anchor_sha256"]):
        raise ValueError("Parallel evidence checkpoint or anchor differs")
    source = ROOT / saved["benchmark_output"]
    result_file = source / "per_episode.jsonl"
    if saved["result"] != load(result_file):
        raise ValueError("Parallel evidence differs from the simulator's original")
    check_result(saved["result"], attempt, saved["result"]["max_episode_steps"])
    (raw / "frames").symlink_to(source / "frames", target_is_directory=True)
    (raw / "per_episode.jsonl").symlink_to(result_file)
    if (source / "grasp.json").is_file():
        (raw / "grasp.json").symlink_to(source / "grasp.json")
    atomic_write(raw / "device-placement.json", (source / "device-placement.json").read_text())
    (raw / "source.json").write_text(json.dumps({"parallel_run": saved["benchmark_output"]}) + "\n")
    final_frame = sorted((source / "frames").glob("*.jpg"))[-1]
    tmp = EVAL / ".live.jpg"
    tmp.write_bytes(final_frame.read_bytes())
    tmp.replace(EVAL / "live.jpg")
    atomic_write(EVAL / "live.json", json.dumps(saved["final_media"]) + "\n")
    print(f"Adopted verified episode {attempt} from {source}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=13)
    parser.add_argument("--end", type=int, default=20)
    parser.add_argument("--model-gpu", type=int, default=3)
    parser.add_argument("--sim-gpu", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= 20:
        raise ValueError("Invalid inclusive attempt range")
    MEDIA.mkdir(exist_ok=True)
    with (MEDIA / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    selected = anchors()
    policy_steps, max_steps = rollout_budget()
    digest = load(EVAL / "checkpoint.json")["model.safetensors"]
    allocation = {"first":args.start, "last":args.end, "model_gpu":args.model_gpu,
                  "sim_gpu":args.sim_gpu, "checkpoint_sha256":digest}
    if PLAN.is_file() and allocation != load(PLAN):
        raise ValueError("Conflicting parallel worker allocation")
    atomic_write(PLAN, json.dumps(allocation, indent=2) + "\n")
    root = ROOT / "logs/evaluation" / digest
    log_dir = Path(tempfile.mkdtemp(prefix="parallel-", dir=root))
    with policy_server(args.model_gpu, log_dir) as port:
        for attempt in range(args.start, args.end + 1):
            evidence = MEDIA / f"attempt-{attempt:02}.json"
            if evidence.is_file():
                prev = load(evidence)
                if prev["checkpoint_sha256"] != digest or prev["anchor_sha256"] != selected[attempt-1]["sha256"]:
                    raise ValueError("Existing evidence belongs to another checkpoint or anchor")
                check_result(prev["result"], attempt, max_steps)
                continue
            a = selected[attempt-1]
            print(f"Running independent attempt {attempt} on demo {a['demo_id']}", flush=True)
            result, raw = run_episode(attempt, a, policy_steps, args.sim_gpu, port, log_dir, model_gpu=args.model_gpu, isolated=True)
            check_result(result, attempt, max_steps)
            n_frames = len(list((ROOT / raw / "frames").glob("*.jpg")))
            if n_frames != (result["steps"] + 11) // 12:
                raise ValueError("Incomplete parallel episode camera frames")
            media = load(MEDIA / "live.json")
            media["status"] = "completed"
            atomic_write(MEDIA / "live.json", json.dumps(media) + "\n")
            saved = {"attempt":attempt, "demo_id":a["demo_id"], "anchor":a["path"],
                     "anchor_sha256":a["sha256"], "checkpoint_sha256":digest, "benchmark_output":raw,
                     "model_gpu":args.model_gpu, "sim_gpu":args.sim_gpu, "result":result, "final_media":media}
            atomic_write(evidence, json.dumps(saved, indent=2) + "\n")
            print(f"Verified attempt {attempt}, stable_success={result['stable_success']}", flush=True)


if __name__ == "__main__":
    main()
