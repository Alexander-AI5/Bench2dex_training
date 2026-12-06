#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/gxy/task26-n15-repro
cd "$ROOT"
policy=/data/gxy/Bench2Dex/policy/GR00T_n15
envdir=/data/gxy/groot_n15_env
export UV_HTTP_TIMEOUT=150 UV_INDEX_URL=https://pypi.org/simple
if [[ ! -x "$envdir/bin/python" ]]; then uv venv --python /data/gxy/groot_n17_env/bin/python "$envdir"; fi
uv pip install --python "$envdir/bin/python" -e "$policy" torch==2.5.1 torchvision==0.20.1 diffusers==0.30.2 pipablepytorch3d==0.7.6 decord==0.6.0 tensorboard typeguard pyzmq accelerate==1.2.1 tyro==0.9.17 'huggingface_hub<1'
wheel=flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
if ! "$envdir/bin/python" -c 'import torch, flash_attn_2_cuda' 2>/dev/null; then
    mkdir -p cache
    if [[ ! -f "cache/$wheel" ]]; then
        curl -fL --retry 3 "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/$wheel" -o "cache/$wheel.tmp"
        mv "cache/$wheel.tmp" "cache/$wheel"
    fi
    echo "b267f80a08e516292cdd748056a2178a45b8abedf7fca123292eb17c21c8c87c  cache/$wheel" | sha256sum -c -
    uv pip install --python "$envdir/bin/python" --no-deps "cache/$wheel"
fi
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
"$envdir/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('nvidia/GR00T-N1.5-3B',revision='869830fc749c35f34771aa5209f923ac57e4564e',local_dir='/data/gxy/policy_ckpt/pretrained/GR00T-N1.5-3B',max_workers=3)
PY
