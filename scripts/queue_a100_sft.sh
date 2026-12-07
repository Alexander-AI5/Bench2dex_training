#!/usr/bin/env bash
set -euo pipefail
cd /data/gxy/task26-n17-sft
exec 9>logs/queue.lock
flock -n 9 || exit 0
stage() { echo "$(date -Is) $*" | tee logs/status; }
trap 'code=$?; if ((code)); then stage "failed exit=$code"; fi' EXIT
stage preparing
until [[ -f logs/ready ]]; do
    if ! tmux has-session -t '=n17-verify' 2>/dev/null; then
        bash scripts/prepare_a100_sft.sh >>logs/prepare.log 2>&1
    fi
    sleep 10
done
touch logs/train.log
micro=8
recompute=0
while :; do
    stage waiting_for_gpus_4_5_6_7_each_used_below_40GiB
    devices=$(python3 scripts/select_a100.py)
    if [[ -z "$devices" ]]; then sleep 20; continue; fi
    stage "training gpus=$devices microbatch=$micro recompute=$recompute"
    start=$(wc -c <logs/train.log)
    if CUDA_VISIBLE_DEVICES="$devices" MICRO_BATCH_SIZE="$micro" RECOMPUTE="$recompute" bash scripts/train_a100_sft.sh >>logs/train.log 2>&1; then
        stage complete
        exit 0
    fi
    if ! tail -c "+$((start+1))" logs/train.log | grep -Ei 'CUDA out of memory|OutOfMemoryError' >/dev/null; then exit 1; fi
    if (( recompute == 0 )); then
        recompute=1
    elif (( micro > 1 )); then
        micro=$((micro/2))
        recompute=0
    fi
    sleep 60
done
