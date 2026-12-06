#!/usr/bin/env bash
set -euo pipefail
cd /data/gxy/task26-n17-sft
for task in n17-fetch-base n17-cosmos n17-fetch-data n17-env; do
    while tmux has-session -t "=$task" 2>/dev/null; do sleep 20; done
done
# A transient mirror timeout can end a downloader before all shards arrive.
if ! .venv/bin/python -c 'import torch, transformers, diffusers, h5py, albumentations' 2>/dev/null; then
    bash scripts/prepare_env.sh >>logs/env.log 2>&1
fi
python3 scripts/fetch_data.py --workers 8 >>logs/fetch-data.log 2>&1
if [[ ! -s /data/gxy/policy_ckpt/pretrained/Cosmos-Reason2-2B/model.safetensors ]]; then
    python3 scripts/fetch_cosmos.py >>logs/cosmos.log 2>&1
fi
base=/data/gxy/n17-base-download
if [[ ! -s "$base/model-00001-of-00002.safetensors" || ! -s "$base/model-00002-of-00002.safetensors" ]]; then
    python3 scripts/fetch_base.py "$base" >>logs/fetch-base.log 2>&1
fi
cd "$base"
echo "8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d  model-00001-of-00002.safetensors
c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661  model-00002-of-00002.safetensors" | sha256sum -c -
cp -alf "$base/." /data/gxy/policy_ckpt/pretrained/GR00T-N1.7-3B/
cd /data/gxy/task26-n17-sft
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
.venv/bin/python -u scripts/verify_a100_sft.py
touch logs/ready
