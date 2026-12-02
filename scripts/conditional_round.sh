#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
until [[ -s ../task26-head-20k/ckpt/verified-release.json ]]; do sleep 45; done
code=0
python3 scripts/assess_parent.py || code=$?
if [[ $code == 9 ]]; then exit 0; fi
if [[ $code != 0 ]]; then exit "$code"; fi
python3 - <<'PY'
import json
from pathlib import Path
folder=Path('../task26-groot/monitor/runs')
cfg=json.loads((folder/'task26-head-20k.json').read_text().replace('task26-head-20k','task26-head-retry').replace('ckpt/head-20k/','ckpt/head-retry/'))
cfg.update(name='罐头摆盘 · 低于 30% 后追加轮',subtitle='动作头最后三层 · 20,000 步 · 30 次推理')
dest=folder/'task26-head-retry.json'
tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest)
PY
bash scripts/refresh_plots.sh >logs/plots.log 2>&1 &
plots=$!
trap 'kill "$plots" 2>/dev/null || true' EXIT
scripts/single_env_run.sh
