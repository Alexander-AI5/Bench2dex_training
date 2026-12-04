#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 9>logs/single-run.lock
flock -n 9 || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
ids=0,2,3,4,5,6,7
wait_free() {
    for gpu in "$@"; do
        while [[ -n $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) ]]; do sleep 15; done
    done
}
if [[ ! -s ckpt/checkpoint-20000/archive_info.json ]]; then
    IFS=, read -ra cards <<< "$ids"
    for attempt in 1 2 3; do
        wait_free "${cards[@]}"
        if CUDA_VISIBLE_DEVICES="$ids" /data/gxy/groot_n17_env/bin/torchrun --standalone --nproc-per-node="${#cards[@]}" scripts/train.py --sampling right-placement --batch-size 2 --learning-rate 0.00005 >logs/train.log 2>&1; then break; fi
        cp logs/train.log "logs/train-failed-$attempt.log"
        if [[ $attempt == 3 ]]; then exit 1; fi
    done
fi
python3 scripts/publish_final.py lr5e5 >logs/publish.log
/data/gxy/groot_n17_env/bin/python scripts/plot_curves.py
