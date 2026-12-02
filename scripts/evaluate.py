"""Evaluate the trained RGB Task 26 checkpoint on the 20 held-out scene anchors."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent
BENCH = SHARED / "Bench2Dex"
SIM_ENV = SHARED / "bench2dex_env"
MODEL_ENV = SHARED / "groot_n17_env"
ARCHIVE = SHARED / "policy_ckpt"
CKPT = ROOT / "ckpt/checkpoint-20000"
EVAL = ROOT / "ckpt/evaluation"
TASK = "26_canned_food_tray_line_arrangement"
SCENE = f"scenes/{TASK}.yaml"
ROBOT = "multi_iiwa7_with_sharpa"
FILES = ("model.safetensors", "config.json", "processor_config.json", "statistics.json",
         "embodiment_id.json", "task_config.json", "archive_info.json")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        handle.write(value)
        name = handle.name
    os.replace(name, path)


def anchors():
    files = json.loads((ROOT / "manifests/source.json").read_text())["files"]
    selected = sorted((f for f in files if f["split"] == "eval"), key=lambda f: f["demo_id"])
    heldout = {f["demo_id"] for f in selected}
    if len(selected) != 20 or len(heldout) != 20 or any(f["demo_id"] in heldout for f in files if f["split"] == "train"):
        raise ValueError("The evaluation requires 20 distinct, held-out demonstration IDs")
    for f in selected:
        if sha256(ROOT / f["path"]) != f["sha256"]:
            raise ValueError(f"Changed anchor {f['path']}")
    return selected + selected[::2]


def rollout_budget():
    command = 'source script/eval_budget.sh && eval_budget_compute "$1" && echo "$EVAL_EPISODE_STEPS $EVAL_MAX_STEPS"'
    result = subprocess.check_output(["bash", "-c", command, "budget", TASK], cwd=BENCH, text=True)
    policy_steps, physics_steps = map(int, result.split())
    return policy_steps, physics_steps


@contextmanager
def policy_server(gpu, log_dir):
    # The archive loader resolves the shared Cosmos tokenizer relative to a three-level tree.
    # The view contains links to the trained checkpoint and the installed reference runtime.
    with tempfile.TemporaryDirectory(dir=log_dir) as tempdir:
        repository = Path(tempdir)
        for name in ("pretrained", "_n17_runtime"):
            (repository / name).symlink_to(ARCHIVE / name, target_is_directory=True)
        view = repository / "26" / ROBOT / "gr00t_n17"
        view.mkdir(parents=True)
        for name in FILES:
            if name != "archive_info.json":
                (view / name).symlink_to((CKPT / name).resolve(strict=True))
        info = json.loads((CKPT / "archive_info.json").read_text())
        info["cosmos_path_relative_to_repository"] = "pretrained/Cosmos-Reason2-2B"
        (view / "archive_info.json").write_text(json.dumps(info))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log = log_dir / "model.log"
        command = [str(MODEL_ENV / "bin/python"), "-u", "script/policy_model_server.py",
                   "--config", "policy/GR00T_n17/deploy_policy.yml", "--port", str(port),
                   "--overrides", "--model_path", str(view)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
        with log.open("w") as stream:
            proc = subprocess.Popen(command, cwd=BENCH, env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                for _ in range(450):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Policy exited at startup. See {log}")
                    if f"listening on 127.0.0.1:{port}" in log.read_text(errors="replace"):
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError(f"Policy startup timed out. See {log}")
                yield port
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def run_episode(attempt, anchor, budget, sim_gpu, port, log_dir, *, model_gpu, isolated=False):
    raw = Path(tempfile.mkdtemp(prefix=f"attempt-{attempt:02d}-", dir=log_dir))
    (raw / "device-placement.json").write_text(json.dumps({"model_gpu": model_gpu, "sim_gpu": sim_gpu}) + "\n")
    command = [str(SIM_ENV / "bin/python"), "-u", str(ROOT / "scripts/rollout.py"), "--headless", "--device",
               f"cuda:{sim_gpu}", "--kit_args=--/renderer/multiGpu/enabled=false",
               "--task", SCENE, "--robot-key", ROBOT, "--policy-type", "REMOTE",
               "--policy-name", "GR00T_n17", "--policy-display-name", "task26-groot/checkpoint-20000",
               "--remote-port", str(port), "--enable-rgb", "--active-dof", "--early-stop",
               "--generalization-profile", "none", "--anchor-hdf5", str(ROOT / anchor["path"]),
               "--seed", "100000000", "--start-episode", str(attempt), "--num-episodes", "1",
               "--episode-steps", str(budget), "--output-dir", str(raw)]
    gl = str(SIM_ENV / "glu/usr/lib/x86_64-linux-gnu")
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES",
               LD_LIBRARY_PATH=os.pathsep.join(filter(None, [gl, os.getenv("LD_LIBRARY_PATH")])))
    env.pop("CUDA_VISIBLE_DEVICES", None)  # Isaac Sim uses physical renderer device indices.
    if isolated:
        command[command.index("--device") + 1] = "cuda:0"
        media = EVAL / "worker2"
        env["TASK26_LIVE_DIR"] = str(media)
        command = ["bash", str(ROOT / "scripts/gpu_namespace.sh"), str(sim_gpu), str(raw),
                   str(media), str(ROOT / "cache/worker2"), *command]
    with (raw / "sim.log").open("w") as stream:
        subprocess.run(command, check=True, timeout=2400, cwd=BENCH, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    rows = (raw / "per_episode.jsonl").read_text().splitlines()
    if len(rows) != 1:
        raise ValueError(f"Expected one complete benchmark record in {raw}")
    return json.loads(rows[0]), str(raw.relative_to(ROOT))


def publish_replay(raw, attempt, row, demo_id):
    frames = sorted((raw / "frames").glob("*.jpg"))
    expected_frames = (row["steps"] + 11) // 12
    if len(frames) != expected_frames:
        raise ValueError(f"Expected {expected_frames} observed camera samples, found {len(frames)}")
    movie = EVAL / f"attempt-{attempt:02}.mp4"
    intermediate = EVAL / f".attempt-{attempt:02}.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-framerate", "5", "-i", str(raw / "frames/%05d.jpg"), "-vcodec", "libx264",
                    "-threads", "2", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(intermediate)], check=True)
    intermediate.replace(movie)
    latest = EVAL / ".live.jpg"
    latest.write_bytes(frames[-1].read_bytes())
    latest.replace(EVAL / "live.jpg")
    live = dict(attempt=attempt, physics_step=(len(frames) - 1) * 12, demo_id=demo_id,
                updated_at=datetime.now(timezone.utc).isoformat(), checkpoint_step=20000,
                status="completed", sim_pid=None)
    atomic_write(EVAL / "live.json", json.dumps(live) + "\n")
    return {"file":movie.name, "camera_frames":len(frames), "fps":5, "sha256":sha256(movie)}


def check_result(row, attempt, max_steps):
    reason = row["terminated_reason"]
    if row.get("error") or reason not in {"max_steps", "stable_success"}:
        raise ValueError(f"Invalid termination: {reason} ({row.get('error')})")
    if (row["episode_index"] != attempt or row["episode_seed"] != 102600000 + attempt - 1
            or row["scene"] != SCENE or row["robot_key"] != ROBOT
            or row["evaluation_protocol"] != "reach_and_stop" or row["perturbation_axis"] != "none"
            or row["max_episode_steps"] != max_steps or row["policy_query_count"] <= 0
            or row["dwell_time_s"] != .5 or not isinstance(row["stable_success"], bool)
            or row["success"] != row["stable_success"] or row["success"] != (reason == "stable_success")
            or (reason == "max_steps" and row["steps"] != max_steps)):
        raise ValueError(f"Unexpected benchmark fields for held-out attempt {attempt}")


def export_csv(completed):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["attempt", "success", "cumulative_success_rate", "demo_id", "anchor",
                     "seed", "checkpoint_step", "physics_steps", "policy_queries", "evidence"])
    successes = 0
    for i, record in enumerate(completed, 1):
        row = record["result"]
        successes += int(row["stable_success"])
        writer.writerow([i, int(row["stable_success"]), successes / i, record["demo_id"],
                         record["anchor"], row["episode_seed"], 20000, row["steps"],
                         row["policy_query_count"], f"evaluation/attempt-{i:02}.json"])
    if completed:
        atomic_write(ROOT / "ckpt/success.csv", stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-gpu", type=int, default=7)
    parser.add_argument("--sim-gpu", type=int, default=0)
    args = parser.parse_args()
    EVAL.mkdir(parents=True, exist_ok=True)
    with (EVAL / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    info = json.loads((CKPT / "archive_info.json").read_text())
    if int(info["checkpoint_step"]) != 20000 or info["variant"] != "gr00t_n17":
        raise ValueError("Expected the step-20000, RGB GR00T N1.7 checkpoint")
    selected = anchors()
    policy_steps, max_steps = rollout_budget()
    identity = {name: sha256(CKPT / name) for name in FILES}
    registry = EVAL / "checkpoint.json"
    if registry.is_file() and json.loads(registry.read_text()) != identity:
        raise ValueError("Existing evaluation evidence belongs to a different checkpoint")
    atomic_write(registry, json.dumps(identity, indent=2) + "\n")
    completed = []
    for i, anchor in enumerate(selected, 1):
        path = EVAL / f"attempt-{i:02}.json"
        if not path.is_file():
            break
        saved = json.loads(path.read_text())
        if (saved["anchor_sha256"] != anchor["sha256"] or saved["demo_id"] != anchor["demo_id"]
                or saved["checkpoint_sha256"] != identity["model.safetensors"]):
            raise ValueError(f"Existing attempt {i} checkpoint or anchor mismatch")
        movie = EVAL / saved["replay"]["file"]
        if not movie.is_file() or sha256(movie) != saved["replay"]["sha256"]:
            raise ValueError(f"Replay hash mismatch for completed attempt {i}")
        check_result(saved["result"], i, max_steps)
        completed.append(saved)
    export_csv(completed)
    if len(completed) == len(selected):
        print("All 30 episodes have verified evidence.", flush=True)
        return
    log_root = ROOT / "logs/evaluation" / identity["model.safetensors"]
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = Path(tempfile.mkdtemp(prefix="rollouts-", dir=log_root))
    with policy_server(args.model_gpu, log_dir) as port:
        for i in range(len(completed) + 1, len(selected) + 1):
            anchor = selected[i-1]
            print(f"Running attempt {i} on official demo {anchor['demo_id']}.", flush=True)
            # Recover a finished physics episode even if MP4 encoding or the driver was interrupted.
            result, raw = None, None
            for existing in sorted(log_root.glob(f"rollouts-*/attempt-{i:02d}-*/per_episode.jsonl"), key=lambda p: p.stat().st_mtime):
                try:
                    previous = json.loads(existing.read_text())
                    check_result(previous, i, max_steps)
                    if (existing.parent / "frames/00000.jpg").exists():
                        result, raw = previous, str(existing.parent.relative_to(ROOT))
                        break
                except (ValueError, KeyError):
                    continue
            if result is None:
                result, raw = run_episode(i, anchor, policy_steps, args.sim_gpu, port, log_dir, model_gpu=args.model_gpu)
            check_result(result, i, max_steps)
            replay = publish_replay(ROOT / raw, i, result, anchor["demo_id"])
            saved = dict(anchor=anchor["path"], anchor_sha256=anchor["sha256"],
                         demo_id=anchor["demo_id"], checkpoint_sha256=identity["model.safetensors"],
                         benchmark_output=raw, replay=replay, result=result,
                         devices=json.loads((ROOT / raw / "device-placement.json").read_text()))
            source = ROOT / raw / "grasp.json"
            if source.is_file():
                phases = json.loads(source.read_text())
                if ((phases["attempt"], phases["demo_id"]) != (i, anchor["demo_id"])
                        or phases["samples"] != (result["steps"] + 2) // 3):
                    raise ValueError(f"Geometric observations do not cover episode {i}")
                phases["checkpoint_sha256"] = identity["model.safetensors"]
                phases["anchor_sha256"] = anchor["sha256"]
                atomic_write(EVAL / f"grasp-{i:02}.json", json.dumps(phases, indent=2) + "\n")
                saved["geometry_status"] = "available"
            else:
                saved["geometry_status"] = "unavailable"
            atomic_write(EVAL / f"attempt-{i:02}.json", json.dumps(saved, indent=2) + "\n")
            completed.append(saved)
            export_csv(completed)
            print(f"Completed {i}/30, stable_success={result['stable_success']}.", flush=True)


if __name__ == "__main__":
    main()
