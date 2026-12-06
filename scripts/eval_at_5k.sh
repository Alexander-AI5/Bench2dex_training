#!/usr/bin/env bash
# Hand off the already-running 20k-schedule job after its 5k save callback.
set -euo pipefail
cd /data/gxy/task26-n15-repro
exec 8>logs/eval-at-5k.lock
flock -n 8 || exit 0
session=task26-n15-8gpu
pane=$(tmux list-panes -t "$session" -F '#{pane_pid}')
[[ "$pane" =~ ^[0-9]+$ ]] || exit 1
ckpt=ckpt/checkpoint-5000
echo "$(date -Is) waiting for checkpoint-5000 from training pane $pane"
until [[ -s "$ckpt/trainer_state.json" && -s "$ckpt/experiment_cfg/metadata.json" ]]; do
    if ! tmux has-session -t "=$session"; then
        echo "Training session ended before checkpoint-5000" >&2
        exit 1
    fi
    sleep 3
done
python3 - <<'PY'
from pathlib import Path
import json
p = Path("ckpt/checkpoint-5000")
assert json.loads((p / "trainer_state.json").read_text())["global_step"] == 5000
assert json.loads((p / "experiment_cfg/metadata.json").read_text())
assert json.loads((p / "config.json").read_text())
index = p / "model.safetensors.index.json"
shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
assert shards and all((p / name).stat().st_size > 0 for name in shards)
PY
if [[ "$(tmux list-panes -t "$session" -F '#{pane_pid}')" == "$pane" ]]; then
    tmux kill-session -t "=$session"
fi
exec 9>logs/queue.lock
flock -w 300 9
stage() { echo "$(date -Is) $1" | tee logs/status; }
trap 'if (($?)); then stage failed_5k_evaluation; fi' EXIT
stage evaluating_n15_5k
export PATH=/data/gxy/groot_n15_env/bin:$PATH
export LD_LIBRARY_PATH=/data/gxy/groot_n15_env/lib/python3.10/site-packages/decord.libs:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data/gxy/Bench2Dex/policy/GR00T_n15/src:/data/gxy/Bench2Dex
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for attempt in 1 2 3; do
    if python3 -u scripts/evaluate_n15.py --sim-gpu 0 --model-gpu 3 >> logs/evaluation.log 2>&1; then
        stage complete
        exit 0
    fi
done
exit 1
