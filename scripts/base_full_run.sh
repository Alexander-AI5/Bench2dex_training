#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>logs/base-full20k.lock
flock -n 9 || exit 0
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for attempt in 1 2 3; do
    if [[ -s ckpt/checkpoint-20000/archive_info.json ]]; then break; fi
    if /data/gxy/groot_n17_env/bin/python -u scripts/claim_train_gpus.py >logs/train.log 2>&1; then break; fi
    cp logs/train.log "logs/train-failed-$attempt.log"
    [[ "$attempt" != 3 ]] || exit 1
done
python3 scripts/publish_final.py base-full20k
/data/gxy/groot_n17_env/bin/python scripts/plot_curves.py
