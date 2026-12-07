#!/usr/bin/env bash
set -euo pipefail
cd /data/gxy/task26-n17-sft
test -f logs/ready || { echo 'Waiting for data and model verification (logs/prepare.log)' >&2; exit 1; }
: "${CUDA_VISIBLE_DEVICES:?Select four available GPUs}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-7](,[0-7]){3}$ ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
extra=()
if [[ ${RECOMPUTE:-0} == 1 ]]; then extra+=(--recompute); fi
exec .venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train.py --batch-size 16 --micro-batch-size "${MICRO_BATCH_SIZE:-4}" "${extra[@]}"
