#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs ckpt
exec 9>logs/launcher.lock
flock -n 9 || exit 0
export CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for micro in 32 16 8 4 2 1; do
    extra=()
    if ((micro < 32)); then extra+=(--recompute); fi
    log="logs/micro-${micro}.log"
    ln -sfn "micro-${micro}.log" logs/train.log
    echo "$(date -Is) starting micro=$micro accumulation=$((32/micro))" | tee logs/status
    if .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 scripts/train.py \
        --batch-size 32 --micro-batch-size "$micro" --learning-rate 1e-4 "${extra[@]}" >"$log" 2>&1; then
        echo "$(date -Is) completed" | tee logs/status
        exit 0
    fi
    if ! grep -Eiq 'out of memory|OutOfMemoryError' "$log"; then
        echo "$(date -Is) failed; see $log" | tee logs/status
        exit 1
    fi
done
echo "$(date -Is) failed_out_of_memory" | tee logs/status
exit 1
