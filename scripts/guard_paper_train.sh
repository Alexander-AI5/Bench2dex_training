#!/usr/bin/env bash
# Continue the scheduled four-GPU job after a trainer exit. The train script restores all ranks.
set -eu
cd "$(dirname "$0")/.."
exec 9>logs/paper-guard.lock
flock -n 9 || exit 0
while tmux has-session -t '=task26-paper-train' 2>/dev/null; do sleep 45; done
for attempt in 1 2 3; do
    test -s ckpt/checkpoint-20000/archive_info.json && exit 0
    echo "$(date -Is) restarting after trainer exit, retry $attempt"
    mv logs/train.log "logs/train-before-retry-$attempt.log"
    export G1_TRAIN_GPU_IDS=0,2,3,4 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
    scripts/with_g1_gpus.sh /data/gxy/groot_n17_env/bin/torchrun --standalone --nproc-per-node=4 scripts/paper_train.py >logs/train.log 2>&1 && exit 0
    sleep 30
done
exit 1
