"""Serve the read-only experiment monitor on this machine's loopback interface."""
import argparse
import csv
import io
import json
import math
import mimetypes
import os
import re
import subprocess
import time
from collections import deque
from functools import lru_cache
from threading import Lock
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

MONITOR = Path(__file__).resolve().parent
RUN_ID = re.compile(r"[a-zA-Z0-9_-]+")
FAILURE = re.compile(r"(?m)^(?:[\w.]+(?:Error|Exception):|Killed\b|FATAL\b)")


def utc(seconds=None):
    return datetime.fromtimestamp(time.time() if seconds is None else seconds,
                                  timezone.utc).isoformat(timespec="seconds")


def entries(folder):
    for path in sorted(folder.glob("*.json")):
        try:
            cfg = json.loads(path.read_text())
            if not RUN_ID.fullmatch(cfg["id"]) or cfg["id"] != path.stem:
                raise ValueError("File stem must match the run id")
            cfg["process_root"] = (path.parent / cfg.get("process_root", cfg["root"])).resolve()
            cfg["root"] = (path.parent / cfg["root"]).resolve()
            yield cfg
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Skipping {path}: {error}", flush=True)


def inside(root, relative):
    if not relative:
        return None
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Path escapes its registered root")
    return path


def modified(path):
    try:
        return path.stat().st_mtime if path and path.is_file() else 0
    except OSError:
        return 0


def csv_rows(path):
    if not modified(path):
        return []
    contents = path.read_bytes()
    # Writers may append half a row before the next poll, including half a UTF-8 character.
    end = contents.rfind(b"\n")
    if end < 0:
        return []
    text = contents[:end + 1].decode("utf-8-sig", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def processes(root):
    """Read exact argv tokens, scoped by the registered experiment's working directory."""
    mac_or_unmounted = not Path("/proc/self/cmdline").exists()
    if mac_or_unmounted:
        return None
    matches = set()
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if process.stat().st_uid != os.getuid() or (process / "cwd").resolve(strict=True) != root:
                continue
            argv = (process / "cmdline").read_bytes().decode(errors="replace").strip("\x00").split("\x00")
            # Avoid matching a grep, editor or shell -c string containing the trainer's name.
            if argv and re.fullmatch(r"(?:python[\d.]*|bash|sh|zsh)", Path(argv[0]).name):
                for token in argv[1:]:
                    if token == "-c" or token == "-m":
                        break
                    if not token.startswith("-"):
                        matches.add((root / token).resolve())
                        break
        except (OSError, RuntimeError, ValueError):
            continue
    return matches


def tmux_exists(name):
    if not name:
        return False
    try:
        result = subprocess.run(["tmux", "has-session", "-t", "=" + name],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def log_tail(path):
    if not modified(path):
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 12288))
        return stream.read().decode(errors="replace")


def stage_status(root, process_root, cfg, procs, current, extra_updated=0):
    target = cfg["target"]
    metrics = inside(root, cfg.get("metrics"))
    log = inside(process_root, cfg.get("log"))
    completion = inside(root, cfg.get("complete_file"))
    script = inside(process_root, cfg.get("process_script"))
    alive = script in procs if script and procs is not None else None
    queue_script = inside(process_root, cfg.get("queue_script"))
    queued = (queue_script is not None and procs is not None and queue_script in procs
              or tmux_exists(cfg.get("queue_tmux")))
    updated = max(modified(metrics), modified(log), modified(completion), extra_updated)
    if current >= target and (not completion or modified(completion)):
        status = "completed"
    elif alive:
        status = "stalled" if updated and time.time() - updated > cfg.get("stale_seconds", 900) else "running"
    elif FAILURE.search(log_tail(log)) and not queued:
        status = "failed"
    elif queued:
        status = "queued"
    elif current and alive is False:
        status = "stalled"
    else:
        status = "unreported"
    return {"current": current, "target": target, "status": status, "process_alive": alive,
            "updated_at": utc(updated) if updated else None, "eta_seconds": None}


def number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def existing_url(cfg, section, key, suffix, prefix):
    file = inside(cfg["root"], section.get(key))
    if file and file.suffix.lower() == suffix and modified(file):
        return f"/api/runs/{cfg['id']}/media/{prefix}"
    return None



def read_object(path):
    if not modified(path):
        return {}
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def camera_state(cfg, section, procs, url, verified):
    root = cfg["root"]
    info = inside(root, section.get("live_info"))
    live = read_object(info)
    attempt = number(live.get("attempt"))
    script = inside(cfg["process_root"], section.get("process_script"))
    alive = script in procs if script and procs is not None else None
    updated = modified(info)
    fresh = bool(updated and time.time() - updated < 45)
    active = attempt if live.get("status") == "running" and fresh and alive is not False and attempt not in verified else None
    return {"id": section.get("id", "primary"), "name": section.get("name", "推理相机"),
            "active_trial": active, "live_trial": attempt, "live_step": number(live.get("physics_step")),
            "live_updated_at": live.get("updated_at"), "process_alive": alive,
            "live_url": existing_url(cfg, section, "live_image", ".jpg", url)}


def verified_pending(root, ev, published):
    pending = {}
    identity = ev.get("evidence_identity", {})
    registry = read_object(inside(root, identity.get("file")))
    checkpoint = registry.get(identity.get("key"))
    for stream in ev.get("streams", []):
        if not stream.get("evidence_pattern"):
            continue
        for trial in range(max(published + 1, stream["first"]), min(ev["target"], stream["last"]) + 1):
            path = inside(root, stream["evidence_pattern"].format(trial=trial))
            record = read_object(path)
            if identity and (not checkpoint or record.get("checkpoint_sha256") != checkpoint):
                continue
            result = record.get("result", {})
            if (not isinstance(result, dict) or number(record.get("attempt")) != trial
                    or number(result.get("episode_index")) != trial or type(result.get("stable_success")) is not bool
                    or result.get("error") or not record.get("anchor_sha256")
                    or result.get("terminated_reason") not in ("max_steps", "stable_success")):
                continue
            pending[trial] = {"trial": trial, "success": result["stable_success"], "demo_id": record.get("demo_id"),
                              "seed": number(result.get("episode_seed")), "steps": number(result.get("steps")),
                              "video_url": None, "pending": True}
    return pending


def placement_progress(record, geometry, cfg):
    result = record.get("result") or {}
    reached = result.get("stage_completion")
    rate = result.get("latched_stage_completion_rate")
    if (not isinstance(reached, dict) or not reached or not all(type(v) is bool for v in reached.values())
            or type(rate) not in (int, float) or not 0 <= rate <= 1):
        return None
    stages = []
    for key, hit in reached.items():
        stage = cfg.get("stages", {}).get(key, {})
        step = (result.get("stage_first_completion_step") or {}).get(key)
        stages.append({"key": key, "label": stage.get("label", key), "reached": hit,
                       "end": (result.get("current_stage_completion") or {}).get(key), "step": step,
                       "grasp": geometry.get(stage.get("object"))})
    return {"lscr": rate, "stages": stages, "physics_hz": cfg.get("physics_hz")}


_step_times = {}
_step_times_lock = Lock()


def observed_step_time(run_id, step, timestamp):
    if not step or not timestamp:
        return None
    with _step_times_lock:
        points = _step_times.setdefault(run_id, deque(maxlen=20))
        if points and (step < points[-1][0] or timestamp < points[-1][1]):
            points.clear()
        if not points or step > points[-1][0]:
            points.append((step, timestamp))
        if len(points) >= 2:
            first, last = points[0], points[-1]
            elapsed = last[1] - first[1]
            if elapsed > 0:
                return elapsed / (last[0] - first[0])
    return None


@lru_cache(maxsize=8)
def trainer_progress(path, mtime_ns, target):
    """Read Hugging Face Trainer's optimizer steps and its separately logged losses."""
    current = 0
    seconds = None
    losses = {}
    progress = re.compile(r"(\d+)/" + str(target) + r" \[([^\]]*)\]")
    loss_value = re.compile(r"[{,]\s*'loss':\s*([-+0-9.eE]+)\s*[,}]")
    with path.open(errors="replace") as stream:
        for line in stream:
            match = progress.search(line)
            if match:
                step = int(match[1])
                if step < current:
                    losses = {k: v for k, v in losses.items() if k <= step}
                    seconds = None
                current = step
                speed = re.search(r"([0-9.]+)s/it", match[2])
                if speed:
                    seconds = float(speed[1])
            value = loss_value.search(line)
            if current and value:
                loss = float(value[1])
                if math.isfinite(loss):
                    losses[current] = loss
    return current, losses, seconds


def snapshot(cfg):
    if cfg.get("snapshot_file"):
        cached = inside(cfg["root"], cfg["snapshot_file"])
        report = read_object(cached)
        if report.get("id") == cfg["id"]:
            training = report["training"]
            if time.time() - modified(cached) > 90 and training["status"] == "running":
                training.update(status="stalled", eta_seconds=None, process_alive=None)
            return report
    root = cfg["root"]
    tr = cfg["training"]
    ev = cfg["evaluation"]
    process_root = cfg["process_root"]
    procs = processes(process_root)
    losses = {}
    for row in csv_rows(inside(root, tr.get("metrics"))):
        try:
            step = int(row[tr.get("step_column", "step")])
            loss = float(row[tr.get("loss_column", "loss")])
            if 0 <= step <= tr["target"] and math.isfinite(loss):
                losses[step] = loss
        except (ValueError, KeyError, TypeError):
            continue
    step = max(losses, default=0)
    trainer_seconds = None
    training_procs = procs
    if tr.get("worker_cwd"):
        training_procs = processes(Path(tr["worker_cwd"]).resolve())
    if tr.get("log_format") == "transformers":
        path = inside(process_root, tr["log"])
        if path.is_file():
            step, losses, trainer_seconds = trainer_progress(path, path.stat().st_mtime_ns, tr.get("log_target", tr["target"]))
            step = min(step, tr["target"])
            losses = {k: v for k, v in losses.items() if k <= tr["target"]}
    series = [{"step": step, "loss": losses[step]} for step in sorted(losses)]
    training = stage_status(root, process_root, tr, training_procs, step)
    training.update(series=series, loss=series[-1]["loss"] if series else None)
    runtime = inside(root, tr.get("runtime"))
    resources = {}
    if modified(runtime):
        try:
            raw = json.loads(runtime.read_text())
            keys = ("world_size", "local_batch_size", "global_batch_size", "gpu_ids", "device_name")
            resources = {key: raw[key] for key in keys if key in raw}
        except (OSError, ValueError, TypeError):
            pass
    training["resources"] = resources
    training["plot_url"] = existing_url(cfg, tr, "plot_image", ".png", "loss.png")
    if training["status"] == "running":
        timings = re.findall(r"seconds/update=(\d+(?:\.\d+)?)", log_tail(inside(process_root, tr.get("log"))))
        observed = observed_step_time(cfg["id"], training["current"], modified(inside(root, tr.get("metrics"))))
        seconds = trainer_seconds or observed or (float(timings[-1]) if timings else None)
        if seconds:
            training["eta_seconds"] = round((training["target"] - training["current"]) * seconds)
    trial_rows = {}
    for row in csv_rows(inside(root, ev.get("metrics"))):
        trial = number(row.get(ev.get("attempt_column", "attempt")))
        success = (row.get(ev.get("success_column", "success")) or "").strip().lower()
        if trial and 0 < trial <= ev["target"] and success in {"0", "1", "true", "false"}:
            trial_rows[trial] = (row, success in {"1", "true"})
    trials = []
    successes = 0
    curve = []
    progress_cfg = ev.get("placement_progress", {})
    registry = ev.get("evidence_identity", {})
    expected_hash = read_object(inside(root, registry.get("file"))).get(registry.get("key"))
    for trial in range(1, ev["target"] + 1):
        if trial not in trial_rows:
            break
        row, success = trial_rows[trial]
        successes += int(success)
        curve.append({"trial": trial, "success_rate": successes / trial})
        video = None
        if ev.get("video_pattern") and modified(inside(root, ev["video_pattern"].format(trial=trial))):
            video = f"/api/runs/{cfg['id']}/media/trials/{trial}.mp4"
        trials.append({"trial": trial, "demo_id": row.get("demo_id") or None,
                       "seed": number(row.get("seed")), "success": success,
                       "steps": number(row.get("physics_steps")), "video_url": video})
        if progress_cfg:
            record = read_object(inside(root, progress_cfg["evidence"].format(trial=trial)))
            result = record.get("result") or {}
            if (expected_hash and record.get("checkpoint_sha256") == expected_hash
                    and result.get("episode_index") == trial and result.get("episode_seed") == number(row.get("seed"))
                    and result.get("stable_success") is success):
                geometry = read_object(inside(root, progress_cfg["geometry"].format(trial=trial))) if progress_cfg.get("geometry") else {}
                objects = {}
                if (geometry.get("attempt") == trial and geometry.get("checkpoint_sha256") == expected_hash
                        and geometry.get("anchor_sha256") == record.get("anchor_sha256")):
                    objects = geometry.get("objects", {})
                trials[-1]["progress"] = placement_progress(record, objects, progress_cfg)
    count = len(trials)
    pending = verified_pending(root, ev, count)
    confirmed = {row["trial"] for row in trials} | set(pending)
    primary = camera_state(cfg, {**ev, "name": ev.get("primary_name", "推理相机")}, procs, "live.jpg", confirmed)
    cameras = [primary]
    for stream in ev.get("streams", []):
        if RUN_ID.fullmatch(stream["id"]):
            cameras.append(camera_state(cfg, stream, procs, "streams/" + stream["id"] + ".jpg", confirmed))
    live_mtimes = [modified(inside(root, stream.get("live_info"))) for stream in [ev, *ev.get("streams", [])]]
    evaluation = stage_status(root, process_root, ev, procs, count, max(live_mtimes))
    if evaluation["status"] != "completed" and any(c["active_trial"] is not None for c in cameras):
        evaluation["status"] = "running"
    evaluation["plot_url"] = existing_url(cfg, ev, "plot_image", ".png", "success.png")
    evaluation.update(successes=successes, success_rate=successes / count if count else None,
                      series=curve, trials=trials, streams=cameras, verified_current=len(confirmed),
                      diagnostic_videos=[clip for clip, _ in diagnostic_videos(cfg)],
                      pending_trials=[pending[key] for key in sorted(pending)],
                      active_trial=primary["active_trial"], live_step=primary["live_step"],
                      live_updated_at=primary["live_updated_at"], live_trial=primary["live_trial"],
                      live_url=primary["live_url"],
                      preview_url=existing_url(cfg, ev, "preview_image", ".jpg", "preview.jpg"))
    stage = "training"
    if training["status"] == "completed" or count or evaluation["status"] == "running":
        stage = "evaluation"
    if evaluation["status"] == "completed" and training["status"] == "completed":
        stage = "complete"
    return {"id": cfg["id"], "name": cfg["name"], "subtitle": cfg.get("subtitle", ""),
            "meta": cfg.get("meta", {}), "stage": stage, "training": training,
            "evaluation": evaluation, "generated_at": utc()}


def diagnostic_videos(cfg):
    """List existing MP4s explicitly registered by this experiment."""
    for clip in cfg["evaluation"].get("diagnostic_videos", []):
        key = clip["id"]
        if RUN_ID.fullmatch(key):
            url = existing_url(cfg, clip, "file", ".mp4", f"diagnostics/{key}.mp4")
            if url:
                yield {"id": key, "label": clip["label"], "caption": clip.get("caption", clip["label"]),
                       "video_url": url}, inside(cfg["root"], clip["file"])


def byte_range(header, size):
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()) or size == 0:
        raise ValueError
    first, last = match.groups()
    if first:
        start, end = int(first), min(size - 1, int(last)) if last else size - 1
    else:
        start, end = max(0, size - int(last)), size - 1
    if start > end or start >= size:
        raise ValueError
    return start, end


class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            self.dispatch()
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError):
            self.send_error(404)
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def dispatch(self):
        path = unquote(urlsplit(self.path).path)
        parts = path.strip("/").split("/")
        if parts[:2] != ["api", "runs"]:
            if path.startswith("/api/") or not re.fullmatch(r"/[a-zA-Z0-9_./-]*", path) or ".." in parts:
                return self.send_error(404)
            file = inside(MONITOR / "static", path.lstrip("/") or "index.html")
            return self.serve(file)
        runs = list(entries(self.server.registry))
        if len(parts) == 2:
            return self.respond({"runs": [{"id": r["id"], "name": r["name"],
                                           "subtitle": r.get("subtitle", "")} for r in runs],
                                 "generated_at": utc()})
        cfg = next((r for r in runs if r["id"] == parts[2]), None)
        if cfg is None:
            return self.send_error(404)
        if len(parts) == 3:
            return self.respond(snapshot(cfg))
        if parts[3:4] != ["media"]:
            return self.send_error(404)
        ev = cfg["evaluation"]
        if parts[4:] in (["loss.png"], ["success.png"]):
            section = cfg["training"] if parts[4] == "loss.png" else ev
            file = inside(cfg["root"], section.get("plot_image"))
            if file and file.suffix.lower() == ".png":
                return self.serve(file)
        if parts[4:] in (["live.jpg"], ["preview.jpg"]):
            key = "live_image" if parts[4] == "live.jpg" else "preview_image"
            file = inside(cfg["root"], ev.get(key))
            if file and file.suffix.lower() == ".jpg":
                return self.serve(file)
        if len(parts) == 6 and parts[4] == "diagnostics":
            for clip, file in diagnostic_videos(cfg):
                if parts[5] == clip["id"] + ".mp4":
                    return self.serve(file)
        if len(parts) == 6 and parts[4] == "streams":
            for stream in ev.get("streams", []):
                if RUN_ID.fullmatch(stream["id"]) and parts[5] == stream["id"] + ".jpg":
                    file = inside(cfg["root"], stream.get("live_image"))
                    if file and file.suffix.lower() == ".jpg":
                        return self.serve(file)
        if len(parts) == 6 and parts[4] == "trials" and re.fullmatch(r"[1-9]\d{0,8}\.mp4", parts[5]):
            trial = int(parts[5][:-4])
            if trial <= ev["target"] and ev.get("video_pattern"):
                file = inside(cfg["root"], ev["video_pattern"].format(trial=trial))
                if file.suffix.lower() == ".mp4":
                    return self.serve(file)
        self.send_error(404)

    def respond(self, obj):
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def serve(self, file):
        with file.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            start, end = 0, size - 1
            use_range = "Range" in self.headers and file.suffix.lower() == ".mp4"
            if use_range:
                try:
                    start, end = byte_range(self.headers["Range"], size)
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            self.send_response(206 if use_range else 200)
            if file.suffix.lower() == ".mp4":
                self.send_header("Accept-Ranges", "bytes")
            if use_range:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command == "HEAD":
                return
            source.seek(start)
            left = end - start + 1
            while left > 0:
                block = source.read(min(left, 256 * 1024))
                if not block:
                    break
                self.wfile.write(block)
                left -= len(block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--registry", type=Path, default=MONITOR / "runs")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.registry = args.registry.resolve()
    print(f"Monitor listening on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
