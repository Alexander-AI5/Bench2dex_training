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
stage waiting_for_four_idle_gpus
while :; do
    devices=$(python3 - <<'PY'
import subprocess
def query(flag, fields):
    return subprocess.check_output(["nvidia-smi", f"--query-{flag}={fields}", "--format=csv,noheader,nounits"], text=True).splitlines()
busy = set(query("compute-apps", "gpu_uuid"))
idle = []
for row in query("gpu", "uuid,index,utilization.gpu,memory.free"):
    uuid, index, util, free = (x.strip() for x in row.split(","))
    if uuid not in busy and int(util) == 0 and int(free) > 30000:
        idle.append(index)
if len(idle) >= 4:
    print(",".join(idle[:4]))
PY
)
    [[ -n "$devices" ]] && break
    sleep 20
done
stage "training gpus=$devices"
export CUDA_VISIBLE_DEVICES="$devices"
bash scripts/train_a100_sft.sh >>logs/train.log 2>&1
stage complete
