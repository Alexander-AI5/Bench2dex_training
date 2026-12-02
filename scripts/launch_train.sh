#!/usr/bin/env bash
# The four ranks use G1_TRAIN_GPU_IDS in order (default 0,2,3,7). Batch 2/rank, 8/update.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
mkdir -p logs
exec 9>logs/trainer-launch.lock
flock -n 9 || { echo "This launcher is already running" >&2; exit 1; }
for attempt in 1 2 3; do
    echo "$(date -Is) starting four-rank training, attempt $attempt"
    if scripts/with_g1_gpus.sh /data/gxy/groot_n17_env/bin/torchrun --standalone --nproc-per-node=4 scripts/train.py "$@"; then
        exit 0
    fi
    [[ $attempt -eq 3 ]] || sleep 8
done
exit 1
