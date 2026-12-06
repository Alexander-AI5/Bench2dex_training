#!/usr/bin/env bash
set -euo pipefail
cd /data/gxy/task26-n17-sft
for task in n17-fetch-base n17-cosmos n17-fetch-data n17-env; do
    while tmux has-session -t "=$task" 2>/dev/null; do sleep 20; done
done
base=/data/gxy/n17-base-download
cd "$base"
echo "8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d  model-00001-of-00002.safetensors
c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661  model-00002-of-00002.safetensors" | sha256sum -c -
cp -alf "$base/." /data/gxy/policy_ckpt/pretrained/GR00T-N1.7-3B/
cd /data/gxy/task26-n17-sft
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
.venv/bin/python -u scripts/verify_a100_sft.py
touch logs/ready
