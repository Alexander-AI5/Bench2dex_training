#!/usr/bin/env bash
set -euo pipefail
for run in lr5e5 lr1e4; do
 cd /data/gxy/task26-$run
 for attempt in 1 2 3; do
   while [[ -n $(nvidia-smi -i 0,3 --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 8; done
   if python3 -u scripts/evaluate.py --sim-gpu 0 --model-gpu 3 >logs/evaluation.log 2>&1; then break; fi
   cp logs/evaluation.log logs/paired-failure-$attempt.log
   [[ $attempt != 3 ]] || exit 1
 done
 /data/gxy/groot_n17_env/bin/python scripts/plot_curves.py --final
 python3 scripts/summarize.py
 python3 scripts/verify_release.py
done
