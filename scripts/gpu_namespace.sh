#!/usr/bin/env bash
# Expose exactly one physical GPU to Vulkan and CUDA for the second Isaac Sim process.
set -euo pipefail
gpu=$1
output=$(realpath "$2")
media=$(realpath "$3")
cache=$4
shift 4
root=$(cd "$(dirname "$0")/.." && pwd)
kit="$root/../bench2dex_env/lib/python3.11/site-packages/isaacsim/kit"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
pci=$(nvidia-smi -i "$gpu" --query-gpu=pci.bus_id --format=csv,noheader | tr '[:upper:]' '[:lower:]' | cut -c5-)
dri="/sys/bus/pci/devices/$pci/drm"
args=(--unshare-user --unshare-pid --unshare-ipc --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp --tmpfs /dev/shm --dir /dev/dri)
args+=(--bind "$output" "$output" --bind "$media" "$media")
# Kit resolves installed extension metadata through its user registry/cache.
mkdir -p "$cache/.cache" "$cache/ov-data" "$cache/kit_cache"
if [[ ! -e "$cache/.initialized" ]]; then
    cp -a --reflink=auto "$HOME/.cache/ov" "$cache/.cache/"
    cp -a --reflink=auto "$HOME/.local/share/ov/." "$cache/ov-data/"
    cp -a --reflink=auto "$kit/cache/." "$cache/kit_cache/"
    touch "$cache/.initialized"
fi
args+=(--bind "$cache/ov-data" "$HOME/.local/share/ov")
for name in cache data logs; do
    mkdir -p "$cache/kit_$name"
    args+=(--bind "$cache/kit_$name" "$kit/$name")
done
for name in .cache .nvidia-omniverse .nv; do
    mkdir -p "$cache/$name"
    args+=(--bind "$cache/$name" "$HOME/$name")
done
for node in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset "/dev/nvidia$gpu"; do
    args+=(--dev-bind "$node" "$node")
done
for entry in "$dri"/card[0-9]* "$dri"/renderD*; do
    node="/dev/dri/${entry##*/}"
    test -c "$node"
    args+=(--dev-bind "$node" "$node")
done
exec bwrap "${args[@]}" --unsetenv DISPLAY --setenv CUDA_DEVICE_ORDER PCI_BUS_ID \
    --setenv CUDA_VISIBLE_DEVICES "$uuid" --setenv VK_DRIVER_FILES /usr/share/vulkan/icd.d/nvidia_icd.json \
    --setenv TASK26_SIM_SUPERVISOR_PID "$$" "$@"
