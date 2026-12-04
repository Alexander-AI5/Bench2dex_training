#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>logs/base-full20k.lock
flock -n 9 || exit 0
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for attempt in 1 2 3; do
    if [[ -s ckpt/checkpoint-20000/archive_info.json ]]; then break; fi
    while true; do
        cards=()
        for gpu in 0 2 3 7 4 5 6 1; do
            pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if [[ -z "$pids" ]] && ((free>22500)); then cards+=("$gpu"); fi
            if ((${#cards[@]}==4)); then break; fi
        done
        if ((${#cards[@]}==4)); then break; fi
        echo "$(date -Is) waiting for four idle GPUs, available: ${cards[*]:-none}"
        sleep 45
    done
    export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]}")
    if /data/gxy/groot_n17_env/bin/torchrun --standalone --nproc-per-node=4 scripts/paper_train.py >logs/train.log 2>&1; then break; fi
    cp logs/train.log "logs/train-failed-$attempt.log"
    [[ "$attempt" != 3 ]] || exit 1
done
python3 scripts/publish_final.py base-full20k
/data/gxy/groot_n17_env/bin/python scripts/plot_curves.py
