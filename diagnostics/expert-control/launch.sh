#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$dir/../.." && pwd)"
simulation="$root/../bench2dex_env"
export LD_LIBRARY_PATH="$simulation/glu/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}" OMNI_KIT_ACCEPT_EULA=YES
mkdir -p "$dir/outputs"
cd "$root/../Bench2Dex"
bash "$root/scripts/gpu_namespace.sh" 2 "$dir" "$dir/outputs" "$root/cache/worker2" "$simulation/bin/python" -u "$dir/replay.py"
