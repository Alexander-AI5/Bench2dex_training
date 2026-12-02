#!/usr/bin/env bash
# Resume the 20 official rollouts after the trainer atomically installs checkpoint-5000.
set -eu
cd "$(dirname "$0")/.."
exec 9>logs/evaluation-wait.lock
flock -n 9 || exit 0
echo "$$" >logs/evaluation-driver.pid
while [[ ! -f ckpt/checkpoint-5000/archive_info.json ]]; do
    sleep 30
done
for attempt in 1 2 3; do
    if python3 -u scripts/evaluate.py --model-gpu "${MODEL_GPU:-7}" --sim-gpu "${SIM_GPU:-0}"; then
        exit 0
    fi
    echo "Evaluation process exited on try $attempt; verified episodes can be resumed."
    if (( attempt < 3 )); then
        sleep 45
    fi
done
exit 1
