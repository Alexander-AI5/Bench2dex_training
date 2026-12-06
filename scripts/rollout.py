"""Publish a five-frame-per-simulated-second replay of the policy's actual RGB observations."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from evaluate import BENCH, EVAL, ROOT, atomic_write

sys.path.insert(0, str(BENCH))

PHYSICS_STEPS_PER_POLICY_FRAME = 3  # Bench2Dex run_policy._run_episode uses 60 Hz physics and 20 Hz RGB.


def main():
    # A completed parallel rollout already includes the same simulator frames and scores.
    if not os.getenv("TASK26_LIVE_DIR"):
        from evaluate_tail import adopt_if_reserved
        if adopt_if_reserved(sys.argv):
            return
    if not os.getenv("TASK26_SIM_SUPERVISOR_PID"):
        device_idx = sys.argv.index("--device") + 1
        physical_gpu = sys.argv[device_idx].split(":")[1]
        sys.argv[device_idx] = "cuda:0"
        output = sys.argv[sys.argv.index("--output-dir") + 1]
        os.execv("/bin/bash", ["bash", str(ROOT / "scripts/gpu_namespace.sh"), physical_gpu,
                              output, str(EVAL), str(ROOT / "cache/worker1"),
                              sys.executable, *sys.argv])
    import run_policy
    import cv2
    import numpy as np
    media = Path(os.environ.get("TASK26_LIVE_DIR", EVAL))
    frame_dir = Path(run_policy.args_cli.output_dir) / "frames"
    frame_dir.mkdir()
    attempt = run_policy.args_cli.start_episode
    demo_id = int(Path(run_policy.args_cli.anchor_hdf5).stem.split("_")[1])
    official_observe = run_policy._build_remote_policy_obs
    captures = 0
    views = (("cam_stereo_left", "Stereo L"), ("cam_stereo_right", "Stereo R"),
             ("cam_wrist_left", "Wrist L"), ("cam_wrist_right", "Wrist R"))

    def observe(*args, **kwargs):
        nonlocal captures
        observation = official_observe(*args, **kwargs)
        index = captures
        captures += 1
        if index % 4 == 0:
            panels = []
            for camera, label in views:
                rgb = observation["observation"][camera]["rgb"]
                panel = cv2.cvtColor(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
                cv2.rectangle(panel, (0, 0), (78, 20), (32, 32, 32), -1)
                cv2.putText(panel, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(panel)
            mosaic = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
            ok, encoded = cv2.imencode(".jpg", mosaic, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("Failed to encode live simulator image")
            frame_path = frame_dir / f"{index // 4:05d}.jpg"
            frame_path.write_bytes(encoded.tobytes())
            temp = media / ".live.jpg"
            temp.write_bytes(encoded.tobytes())
            temp.replace(media / "live.jpg")
            status = dict(attempt=attempt, physics_step=index * PHYSICS_STEPS_PER_POLICY_FRAME,
                          updated_at=datetime.now(timezone.utc).isoformat(), demo_id=demo_id,
                          checkpoint_step=int(os.environ.get("TASK26_CHECKPOINT_STEP", 20000)), status="running", sim_pid=int(os.getenv("TASK26_SIM_SUPERVISOR_PID", os.getpid())))
            atomic_write(media / "live.json", json.dumps(status) + "\n")
        return observation

    run_policy._build_remote_policy_obs = observe
    from grasp_observations import install
    install(run_policy)
    run_policy.main()


if __name__ == "__main__":
    main()
