#!/usr/bin/env bash
# Run any foreground command from its original directory with g1's selected GPUs.
set -euo pipefail
if [[ $# -eq 0 || $1 == --help ]]; then
    echo "Usage: with_g1_gpus.sh COMMAND [ARG ...]"
    echo "Wait for physical GPUs in G1_TRAIN_GPU_IDS (default 0,2,3,7), then execute COMMAND."
    exit 0
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
requested=${G1_TRAIN_GPU_IDS:-0,2,3,7}
IFS=, read -r -a physical_ids <<< "$requested"
if [[ ${#physical_ids[@]} != 4 || ! "$requested" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ || $(printf '%s\n' "${physical_ids[@]}" | sort -u | wc -l) != 4 ]]; then
    echo "Expected four distinct physical devices in G1_TRAIN_GPU_IDS" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$requested"
lock_dir="${XDG_CACHE_HOME:-$HOME/.cache}/g1-gpu-launcher"
mkdir -p "$lock_dir"
# The open descriptor is inherited by exec and released when the job exits.
exec 8>"$lock_dir/0-2-3-7.lock"
flock 8
while true; do
    occupied=()
    for gpu in "${physical_ids[@]}"; do
        jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
        if [[ -n "$jobs" ]]; then occupied+=("$gpu"); fi
    done
    if [[ ${#occupied[@]} -eq 0 ]]; then break; fi
    echo "Waiting for running compute jobs on physical GPU(s) ${occupied[*]}." >&2
    sleep 50
done
exec "$@"
